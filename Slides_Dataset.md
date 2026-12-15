# Slides Detection Dataset

For the slide analysis component of this project, we created a custom dataset for detecting presentation slides in video frames.

The dataset was manually annotated using Roboflow and was used to train and fine-tune our slide detection model. The dataset is divided into training, validation, and testing sets.

The complete dataset can be accessed from the following link:

[Slides Detection Dataset](https://drive.google.com/drive/folders/1zUud9wjfsMxWPiAL7OmPsW-hNbZ17w5l?usp=sharing)

## Recovered export

The June 27, 2025 Roboflow COCO export contains 579 distinct original filenames in the image metadata. Each JPEG has one slide bounding box at 640 × 640 resolution. The three training versions per filename account for the larger exported image count.

| Partition | Source filenames | JPEGs | Slide boxes |
| --- | ---: | ---: | ---: |
| Training | 406 | 1,218 | 1,218 |
| Validation | 116 | 116 | 116 |
| Test | 57 | 57 | 57 |
| Total | 579 | 1,391 | 1,391 |

The source filenames are disjoint and there are no cross-partition byte-identical JPEGs. Four test frames have visually similar neighbors in training or validation under the [screening procedure](evaluation/README.md). The original recording identifiers and the exact training transformations are unavailable. Treat the supplied test split as a frame-level evaluation. It does not establish generalization to unseen recordings.

See the [configuration notebook](notebooks/detector_training_audit.ipynb) and [COCO audit](evaluation/results/dataset.json) for checksums and reproduction details. The exported data and model weights remain local.
