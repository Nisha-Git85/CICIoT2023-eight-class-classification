# CDIL-CNN source

`src/cdil_cnn.py` contains the exact CDILBlock and CDILCNN class definitions extracted from the completed experiment. Only the import context and module documentation were added. Importing this file does not start training.

`src/cdil_cnn_original_scripts/` contains unchanged copies of run_cdil_cnn.py and its required run_extension.py. These preserve the actual training/evaluation implementation for inspection. They are not standalone portable training commands: the original runner expects the extension folder layout, existing full_classification_run arrays, audit metadata, smoke reports, and checkpoints. Use the original experiment location for any authorized resume; moving these copies does not migrate checkpoint compatibility.

The model has three 20-channel residual circular dilated convolution blocks (kernel 3, dilations 1/2/4), weight normalization, ReLU, global average pooling, and an eight-class output. It uses the same 39 numerical features in fixed order, not chronological traffic. Reference: https://github.com/LeiCheng-no/CDIL-CNN .

No data, models, checkpoints or predictions were copied. No training, evaluation, Git commit or push was performed. Syntax was checked without executing the training scripts.

Original script SHA-256 hashes:

{
  "run_cdil_cnn.py": "2bad36a80ab5191c5baaf5c844af5b9843ea4d4bb04bf859dd2dfd3c90a39ab3",
  "run_extension.py": "4c9f8a8b42963c03fa25b09c7cc3dfb6132ebbdbe4871b9aa4e061f41f683d04"
}
