GPT-OSS-20B Model Directory
===========================

Place the gpt-oss-20b model files in this directory.

Expected structure:
model/
├── config.json
├── tokenizer.json
├── tokenizer_config.json
├── special_tokens_map.json
├── model.safetensors (or pytorch_model.bin / model-*.safetensors)
└── ... (other model files)

The pipeline will automatically look for the model in this directory.
If you need to use a different path, update MODEL_PATH in config.py.
