---
license: cc-by-4.0
language:
- en
task_categories:
- visual-question-answering
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.parquet
  - split: validation
    path: data/validation.parquet
---

# VizWiz named photo checks for the White Circle Halo Competition

This derived dataset reproduces the complete multimodal training set used by the Gemma photo-check entry. The train split has 3,479 rows from 1,020 public VizWiz training photos. Four different photos supply 14 validation records for the training configuration. The separate qualification and confirmation benchmarks use different source IDs. Each row embeds its original image and contains the training question and assistant target. The same photograph may have binary rows, several supported flaws and extra rows for infrequent flaws. The competition recipe pins the original VQA and quality annotation checksums and the complete row-construction code.

Photographers contributed real questions and photographs, which can contain personal details. The source teams describe the capture context, consent and terms. Cite Gurari et al., *VizWiz Grand Challenge: Answering Visual Questions from Blind People*, and Chiu et al., *Assessing Image Quality Issues for Real-World Problems*. CC BY 4.0 applies to the original VizWiz photographs and questions. The quality annotation repository provides its files under the MIT license. A target here represents people judging a question unanswerable alongside a visible defect. These records do not say whether a later photo would obtain an answer. [VizWiz release and terms](https://vizwiz.org/tasks-and-datasets/vqa/) · [Quality annotations and license](https://github.com/chiutaiyin/VizWiz-QualityIssues)
