from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

import onnx2tf
from onnx2tf.tflite_builder.ir import ModelIR, OperatorIR, TensorIR
from onnx2tf.tflite_builder.passes.probable_nhwc_axis_sanitizer import (
    sanitize_probable_nhwc_axis_sensitive_ops,
)


def _add_tensor(
    model_ir: ModelIR,
    name: str,
    shape: list[int],
    *,
    dtype: str = "FLOAT32",
    data: np.ndarray | None = None,
) -> None:
    model_ir.tensors[name] = TensorIR(
        name=name,
        dtype=dtype,
        shape=[int(v) for v in shape],
        shape_signature=[int(v) for v in shape],
        data=data,
        is_variable=data is None,
    )


def test_sanitize_preserves_nchw_concat_behind_quantize_dequantize() -> None:
    model_ir = ModelIR("nchw_concat_behind_dq")
    model_ir.inputs = ["a_nhwc", "b_nhwc"]
    model_ir.outputs = ["cat"]
    _add_tensor(model_ir, "a_nhwc", [1, 7, 7, 232])
    _add_tensor(model_ir, "b_nhwc", [1, 7, 7, 232])
    _add_tensor(model_ir, "perm", [4], dtype="INT32", data=np.asarray([0, 3, 1, 2], dtype=np.int32))
    _add_tensor(model_ir, "a_nchw", [1, 232, 7, 7])
    _add_tensor(model_ir, "b_nchw", [1, 232, 7, 7])
    _add_tensor(model_ir, "qa", [1, 232, 7, 7], dtype="INT8")
    _add_tensor(model_ir, "qb", [1, 232, 7, 7], dtype="INT8")
    _add_tensor(model_ir, "da", [1, 232, 7, 7])
    _add_tensor(model_ir, "db", [1, 232, 7, 7])
    _add_tensor(model_ir, "cat", [1, 464, 7, 7])

    model_ir.operators = [
        OperatorIR(op_type="TRANSPOSE", inputs=["a_nhwc", "perm"], outputs=["a_nchw"], options={}),
        OperatorIR(op_type="TRANSPOSE", inputs=["b_nhwc", "perm"], outputs=["b_nchw"], options={}),
        OperatorIR(op_type="QUANTIZE", inputs=["a_nchw"], outputs=["qa"], options={}),
        OperatorIR(op_type="QUANTIZE", inputs=["b_nchw"], outputs=["qb"], options={}),
        OperatorIR(op_type="DEQUANTIZE", inputs=["qa"], outputs=["da"], options={}),
        OperatorIR(op_type="DEQUANTIZE", inputs=["qb"], outputs=["db"], options={}),
        OperatorIR(op_type="CONCATENATION", inputs=["da", "db"], outputs=["cat"], options={"axis": 1}),
    ]

    stats = sanitize_probable_nhwc_axis_sensitive_ops(model_ir)
    assert stats["sanitized_probable_nhwc_axis_sensitive_ops"] == 0
    assert model_ir.operators[-1].options["axis"] == 1
    assert model_ir.tensors["cat"].shape == [1, 464, 7, 7]


def test_sanitize_still_rewrites_plain_nhwc_concat() -> None:
    model_ir = ModelIR("plain_nhwc_concat")
    model_ir.inputs = ["a", "b"]
    model_ir.outputs = ["cat"]
    _add_tensor(model_ir, "a", [1, 8, 7, 7])
    _add_tensor(model_ir, "b", [1, 8, 7, 7])
    _add_tensor(model_ir, "cat", [1, 16, 7, 7])
    model_ir.operators = [
        OperatorIR(op_type="CONCATENATION", inputs=["a", "b"], outputs=["cat"], options={"axis": 1}),
    ]

    stats = sanitize_probable_nhwc_axis_sensitive_ops(model_ir)
    assert stats["sanitized_probable_nhwc_axis_sensitive_ops"] == 1
    assert model_ir.operators[0].options["axis"] == 3
    assert model_ir.tensors["cat"].shape == [1, 8, 7, 14]


def test_e2e_nchw_qdq_concat_reshape_matches_onnx_reference() -> None:
    import onnxruntime as ort
    from ai_edge_litert import schema_py_generated as fb
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    w_eye = np.eye(8, dtype=np.float32).reshape(8, 8, 1, 1)
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Conv", ["a", "w_eye"], ["ca"], kernel_shape=[1, 1]),
                helper.make_node("Conv", ["b", "w_eye"], ["cb"], kernel_shape=[1, 1]),
                helper.make_node("QuantizeLinear", ["ca", "sc", "zp"], ["qa"]),
                helper.make_node("DequantizeLinear", ["qa", "sc", "zp"], ["da"]),
                helper.make_node("QuantizeLinear", ["cb", "sc", "zp"], ["qb"]),
                helper.make_node("DequantizeLinear", ["qb", "sc", "zp"], ["db"]),
                helper.make_node("Concat", ["da", "db"], ["cat"], axis=1),
                helper.make_node("QuantizeLinear", ["cat", "sc", "zp"], ["qc"]),
                helper.make_node("DequantizeLinear", ["qc", "sc", "zp"], ["dc"]),
                helper.make_node("Reshape", ["dc", "tgt"], ["y"]),
            ],
            "shuffle_stage4_concat",
            [
                helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 8, 7, 7]),
                helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 8, 7, 7]),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 8, 7, 7])],
            [
                numpy_helper.from_array(w_eye, "w_eye"),
                numpy_helper.from_array(np.float32(0.25), "sc"),
                numpy_helper.from_array(np.uint8(128), "zp"),
                numpy_helper.from_array(np.array([1, 2, 8, 7, 7], dtype=np.int64), "tgt"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 13)],
        ir_version=9,
    )
    onnx.checker.check_model(model, full_check=True)

    rng = np.random.default_rng(0)
    a = rng.integers(-4, 5, (1, 8, 7, 7)).astype(np.float32) * 0.25
    b = rng.integers(-4, 5, (1, 8, 7, 7)).astype(np.float32) * 0.25

    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        mp = td / "m.onnx"
        onnx.save(model, mp)
        y_ort = ort.InferenceSession(str(mp), providers=["CPUExecutionProvider"]).run(["y"], {"a": a, "b": b})[0]
        onnx2tf.convert(input_onnx_file_path=str(mp), output_folder_path=str(td), non_verbose=True)
        tfl = td / "m_float32.tflite"
        fbm = fb.ModelT.InitFromPackedBuf(tfl.read_bytes(), 0)
        cat_op = next(
            op for op in fbm.subgraphs[0].operators
            if fbm.operatorCodes[op.opcodeIndex].builtinCode == fb.BuiltinOperator.CONCATENATION
        )
        assert int(cat_op.builtinOptions.axis) == 1

        it = Interpreter(model_path=str(tfl), num_threads=1, experimental_op_resolver_type=OpResolverType.AUTO)
        it.allocate_tensors()
        in_dets = {d["name"].split(":")[0]: d for d in it.get_input_details()}
        a_in = np.ascontiguousarray(a.transpose(0, 2, 3, 1)) if tuple(in_dets["a"]["shape"]) == (1, 7, 7, 8) else a
        b_in = np.ascontiguousarray(b.transpose(0, 2, 3, 1)) if tuple(in_dets["b"]["shape"]) == (1, 7, 7, 8) else b
        it.set_tensor(in_dets["a"]["index"], a_in)
        it.set_tensor(in_dets["b"]["index"], b_in)
        it.invoke()
        y_tfl = it.get_tensor(it.get_output_details()[0]["index"])
        np.testing.assert_allclose(y_tfl, y_ort, atol=1e-5)
