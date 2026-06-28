#!/usr/bin/env python3
"""Run the C++ pybind inference and dump the MLPAR output for comparison.

This uses the existing test_paddleocr_vl_lib.py but intercepts the MLPAR output.
However, the pybind module doesn't expose intermediate tensors, so we'll
instead rely on the Python dump and note the expected alignments.

For a proper C++ dump, the dump_tensors.cc needs to be compiled on the board.
"""

import sys
import os
import numpy as np

lib_dir = r"/root/demo_paddleocr_vl/rknn3-model-zoo/examples/paddleocr_vl/python_binding/build"
sys.path.insert(0, lib_dir)
import paddleocr_vl

model = paddleocr_vl.PaddleOCRVL()
model.init(r"/root/demo_paddleocr_vl/model", vision_core_mask=0xff, mlpar_core_mask=0xff, llm_core_mask=0xff)
result = model.run(r"/root/demo_paddleocr_vl/model/test.png")

print("=" * 90)
print("OCR Result:")
print(result["text"])
print("=" * 90)

model.release()