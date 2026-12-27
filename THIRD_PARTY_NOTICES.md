# Third-party software and models

The source files of this repository hold none of the software and models below. `scripts/get_models.sh` downloads them from their sources, and `make deploy`
installs them with the library. One model is a file of our own making and is attached to a release of this repository: the ONNX export of gliner2-multi-v1. Whoever passes on a prepared installation passes these parts on too, and must keep their license terms.

## ONNX Runtime 1.32.0

- Source: https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0
- License: MIT. Copyright (c) Microsoft Corporation.
- Used unchanged. The license text and the notices of the parts inside it are in `third_party/onnxruntime/LICENSE` and
  `third_party/onnxruntime/ThirdPartyNotices.txt` after the download.

## paraphrase-multilingual-MiniLM-L12-v2 (models `minilm` and `minilm-fp32`, optional)

- Source: https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2, revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42
- License: Apache License 2.0, https://www.apache.org/licenses/LICENSE-2.0
- By the sentence-transformers project. Nils Reimers and Iryna Gurevych: Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks,
  EMNLP 2019, https://arxiv.org/abs/1908.10084
- Changed form, same values: `tools/prepare_model` moves the weights to a second file and compiles `tokenizer.json` to a binary file.

## multilingual-e5-small (models `e5-small`, the default, and `e5-small-fp32`)

- Source: https://huggingface.co/intfloat/multilingual-e5-small, revision 614241f622f53c4eeff9890bdc4f31cfecc418b3
- License: MIT, as stated on the model page. By Liang Wang and others: Multilingual E5 Text Embeddings, 2024, https://arxiv.org/abs/2402.05672
- Changed form, same values, as above.

## multilingual-reranker-small (function `vai.rerank`, optional)

- Source: https://huggingface.co/Horizon-Labs/multilingual-reranker-small, revision 71cee4be46041e0d204350b57189e5903fe735e1
- License: Apache License 2.0, as stated on the model page.
- Changed form, same values, as above.

## gliner2-multi-v1 (function `vai.classify`, optional)

- Source: https://huggingface.co/fastino/gliner2-multi-v1, revision ce747d79a8e362d3dee0b0b26d1201f7f1a8615a
- License: Apache License 2.0, as stated on the model page; the text of the license is attached to the release. By Fastino AI, https://arxiv.org/abs/2507.18546
- Built on microsoft/mdeberta-v3-base, https://huggingface.co/microsoft/mdeberta-v3-base, MIT License, Copyright (c) Microsoft Corporation.
- Changed form: exported to ONNX with `tools/classify/export.py`; `tokenizer.json` compiled to a binary file.

## Unicode data (in this repository: `src/tokenizer/unicode_tables.inc`)

- Made from the Unicode 17.0.0 character data, https://www.unicode.org/Public/17.0.0/ucd/
- Copyright (c) 1991-2025 Unicode, Inc. Unicode License v3, https://www.unicode.org/license.txt
