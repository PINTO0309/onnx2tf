from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

import onnx2tf
from onnx2tf.tflite_builder.ir import ModelIR, OperatorIR, QuantParamIR, TensorIR
from onnx2tf.tflite_builder.passes.input_passthrough_layout import (
    _optimize_leading_input_transpose_passthrough_chains,
)


def test_input_passthrough_preserves_quantization_unit() -> None:
    model_ir = ModelIR("input_passthrough_preserve_q")
    model_ir.inputs = ["x"]
    model_ir.outputs = ["y"]
    q = QuantParamIR(scale=[0.5], zero_point=[0], quantized_dimension=0)
    model_ir.tensors = {
        "x": TensorIR(name="x", dtype="INT8", shape=[1, 2, 2, 4], shape_signature=[1, 2, 2, 4], quantization=None),
        "perm_in": TensorIR(name="perm_in", dtype="INT32", shape=[4], shape_signature=[4], data=np.asarray([0, 3, 1, 2], dtype=np.int32), is_variable=False),
        "x_nchw": TensorIR(name="x_nchw", dtype="INT8", shape=[1, 4, 2, 2], shape_signature=[1, 4, 2, 2], quantization=q),
        "dx": TensorIR(name="dx", dtype="FLOAT32", shape=[1, 4, 2, 2], shape_signature=[1, 4, 2, 2]),
        "perm_out": TensorIR(name="perm_out", dtype="INT32", shape=[4], shape_signature=[4], data=np.asarray([0, 2, 3, 1], dtype=np.int32), is_variable=False),
        "y": TensorIR(name="y", dtype="FLOAT32", shape=[1, 2, 2, 4], shape_signature=[1, 2, 2, 4]),
    }
    model_ir.operators = [
        OperatorIR(op_type="TRANSPOSE", inputs=["x", "perm_in"], outputs=["x_nchw"]),
        OperatorIR(op_type="DEQUANTIZE", inputs=["x_nchw"], outputs=["dx"]),
        OperatorIR(op_type="TRANSPOSE", inputs=["dx", "perm_out"], outputs=["y"]),
    ]

    stats = _optimize_leading_input_transpose_passthrough_chains(model_ir)
    assert stats == {"rewritten_leading_input_transpose_passthrough_chains": 1}
    assert model_ir.tensors["x"].quantization is not None
    assert model_ir.tensors["x"].quantization.scale == [0.5]
    assert model_ir.tensors["x"].quantization.zero_point == [0]


def test_input_passthrough_skips_per_channel_input_quantization() -> None:
    model_ir = ModelIR("input_passthrough_skip_per_channel_q")
    model_ir.inputs = ["x"]
    model_ir.outputs = ["y"]
    q_pc = QuantParamIR(scale=[0.25, 0.5, 1.0, 2.0], zero_point=[0, 0, 0, 0], quantized_dimension=1)
    model_ir.tensors = {
        "x": TensorIR(name="x", dtype="INT8", shape=[1, 2, 2, 4], shape_signature=[1, 2, 2, 4], quantization=None),
        "perm_in": TensorIR(name="perm_in", dtype="INT32", shape=[4], shape_signature=[4], data=np.asarray([0, 3, 1, 2], dtype=np.int32), is_variable=False),
        "x_nchw": TensorIR(name="x_nchw", dtype="INT8", shape=[1, 4, 2, 2], shape_signature=[1, 4, 2, 2], quantization=q_pc),
        "dx": TensorIR(name="dx", dtype="FLOAT32", shape=[1, 4, 2, 2], shape_signature=[1, 4, 2, 2]),
        "perm_out": TensorIR(name="perm_out", dtype="INT32", shape=[4], shape_signature=[4], data=np.asarray([0, 2, 3, 1], dtype=np.int32), is_variable=False),
        "y": TensorIR(name="y", dtype="FLOAT32", shape=[1, 2, 2, 4], shape_signature=[1, 2, 2, 4]),
    }
    model_ir.operators = [
        OperatorIR(op_type="TRANSPOSE", inputs=["x", "perm_in"], outputs=["x_nchw"]),
        OperatorIR(op_type="DEQUANTIZE", inputs=["x_nchw"], outputs=["dx"]),
        OperatorIR(op_type="TRANSPOSE", inputs=["dx", "perm_out"], outputs=["y"]),
    ]

    stats = _optimize_leading_input_transpose_passthrough_chains(model_ir)
    assert stats == {"rewritten_leading_input_transpose_passthrough_chains": 0}


def test_e2e_int8_graph_input_dq_add_preserves_quantization() -> None:
    from ai_edge_litert import schema_py_generated as fb
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    b_arr = np.array([[[[1]], [[2]], [[-1]], [[0]]]], dtype=np.int8)
    sc = np.array([0.25, 0.5, 1.0, 2.0], dtype=np.float32)
    m = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("DequantizeLinear", ["x", "xs", "xz"], ["dx"]),
                helper.make_node("DequantizeLinear", ["b", "bs", "bz"], ["db"], axis=1),
                helper.make_node("Add", ["dx", "db"], ["y"]),
            ],
            "input_dq_add",
            [helper.make_tensor_value_info("x", TensorProto.INT8, [1, 4, 2, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 2, 2])],
            [
                numpy_helper.from_array(np.float32(0.5), "xs"),
                numpy_helper.from_array(np.int8(0), "xz"),
                numpy_helper.from_array(b_arr, "b"),
                numpy_helper.from_array(sc, "bs"),
                numpy_helper.from_array(np.zeros(4, dtype=np.int8), "bz"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 19)],
        ir_version=9,
    )
    onnx.checker.check_model(m, full_check=True)
    x = np.array([[[[1, 0], [0, 2]], [[2, 1], [-1, 0]], [[0, 1], [2, -1]], [[1, -1], [0, 1]]]], dtype=np.int8)
    y_ref = ReferenceEvaluator(m).run(["y"], {"x": x})[0]

    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "m.onnx"
        onnx.save(m, mp)
        onnx2tf.convert(input_onnx_file_path=str(mp), output_folder_path=td, non_verbose=True)
        tfl = Path(td) / "m_float32.tflite"
        fbm = fb.ModelT.InitFromPackedBuf(tfl.read_bytes(), 0)
        t0 = fbm.subgraphs[0].tensors[0]
        assert t0.quantization is not None
        assert list(t0.quantization.scale) == [0.5]
        assert list(t0.quantization.zeroPoint) == [0]

        it = Interpreter(model_path=str(tfl), num_threads=1, experimental_op_resolver_type=OpResolverType.AUTO)
        it.allocate_tensors()
        it.set_tensor(it.get_input_details()[0]["index"], np.ascontiguousarray(x.transpose(0, 2, 3, 1)))
        it.invoke()
        y_tfl = it.get_tensor(it.get_output_details()[0]["index"]).transpose(0, 3, 1, 2)
        np.testing.assert_allclose(y_tfl, y_ref, atol=1e-5)


def test_e2e_uint8_graph_input_dq_mul_matches_reference() -> None:
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    b_arr = np.array([[[[129]], [[130]], [[126]], [[132]]]], dtype=np.uint8)
    sc = np.array([0.25, 0.5, 1.0, 2.0], dtype=np.float32)
    m = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("DequantizeLinear", ["x", "xs", "xz"], ["dx"]),
                helper.make_node("DequantizeLinear", ["b", "bs", "bz"], ["db"], axis=1),
                helper.make_node("Mul", ["dx", "db"], ["y"]),
            ],
            "input_u8_dq_mul",
            [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, 4, 2, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 2, 2])],
            [
                numpy_helper.from_array(np.float32(0.25), "xs"),
                numpy_helper.from_array(np.uint8(128), "xz"),
                numpy_helper.from_array(b_arr, "b"),
                numpy_helper.from_array(sc, "bs"),
                numpy_helper.from_array(np.full(4, 128, dtype=np.uint8), "bz"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 19)],
        ir_version=9,
    )
    onnx.checker.check_model(m, full_check=True)
    x = np.array([[[[129, 128], [130, 126]], [[132, 129], [127, 128]], [[128, 130], [131, 125]], [[129, 127], [128, 132]]]], dtype=np.uint8)
    y_ref = ReferenceEvaluator(m).run(["y"], {"x": x})[0]

    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "m.onnx"
        onnx.save(m, mp)
        onnx2tf.convert(input_onnx_file_path=str(mp), output_folder_path=td, non_verbose=True)
        tfl = Path(td) / "m_float32.tflite"
        it = Interpreter(model_path=str(tfl), num_threads=1, experimental_op_resolver_type=OpResolverType.AUTO)
        it.allocate_tensors()
        it.set_tensor(it.get_input_details()[0]["index"], np.ascontiguousarray(x.transpose(0, 2, 3, 1)))
        it.invoke()
        y_tfl = it.get_tensor(it.get_output_details()[0]["index"]).transpose(0, 3, 1, 2)
        np.testing.assert_allclose(y_tfl, y_ref, atol=1e-5)
