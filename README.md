<img width="400" height="69" alt="BehaveAI_400" src="https://github.com/user-attachments/assets/6fb5cd16-d266-4e8b-9513-1734a45813bf" />

This is the original maintained repo for BehaveAI (https://github.com/troscianko/BehaveAI)

# A framework for detecting, classifying and tracking moving objects

BehaveAI is a user-friendly tool that identifies and classifies animals and other objects in video footage from their movement as well as their static appearance. The framework converts motion information into false colours that allow both the human annotator and convolutional neural network (CNN) to easily identify patterns of movement. The framework integrates both motion streams and static streams in a similar fashion to the mammalian visual system, separating the tasks of detection and classification.

The framework also supports hierarchical models (e.g. detect something from it's movement, then work out what exactly it is from conventional static appearance, or vice-versa); and semi-supervised annotation, allowing the annotator to rapidly correct errors made by initial models, making for a more efficient and effective training process.

![BehaveAI_flies](https://github.com/user-attachments/assets/99ae83fb-c001-4d5a-8338-0607a914d0c4)


#### Key features:
- Identifies objects and their behaviour based on motion and/or static appearance
- Fast user-friendly annotation - in under an hour you can create a powerful tracking model
- Identifies small (2 px!), fast moving, and motion-blurred targets
- Can track any type(s) of animal/object
- Tracks multiple individuals, classifying the behaviour of each independently
- Semi-supervised annotation allows you to learn where the models are weak and focus on improving performance
- Tools for inspecting and editing the annotation library
- Live (edge) support - record videos, train, then run live video processing using the user interface
- Built around the versatile [YOLO](https://github.com/ultralytics/ultralytics) (You Only Look Once) architecture
- Computationally efficient - runs fine on low-end devices without GPUs
- Intuitive user interface with installers for Windows and Linux (including Raspberry Pi) and full user-interface. Also works on MacOS but currently no installer.
- Free & open source ([GNU Afferro General Public License](https://github.com/troscianko/BehaveAI/blob/main/LICENSE))
- NEW (September 2026) supports oriented bounding boxes and can track the orientation of objects/animals.

## User guide & installation instructions

See the project wiki [here](https://github.com/troscianko/BehaveAI/wiki) for detailed user guide and installation instructions.

## Paper & Citation:
[PLOS Biology publication](https://doi.org/10.1371/journal.pbio.3003632)

If you use BehaveAI please cite:

* Troscianko, Jolyon, Thomas A. O’Shea-Wheller, James A. M. Galloway, and Kevin J. Gaston. (2026) 'BehaveAI Enables Rapid Detection and Classification of Objects and Behavior from Motion’. _PLOS Biology_ 24, no. 2 (2026): e3003632. https://doi.org/10.1371/journal.pbio.3003632.


## Video Guide (v1.2):
[<img width="350" alt="Screenshot from 2025-11-04 17-38-49" src="https://github.com/user-attachments/assets/5d76855e-d24f-4107-a6b9-c13aa98e6f79" />](https://www.youtube.com/watch?v=atEL14nxz9s)


See the [project Wiki](https://github.com/troscianko/BehaveAI/wiki) for detailed instructions.

## Command-line batch classification

`BehaveAI_classify_track.py` can process the input directory configured by a project, or
an explicit video supplied on the command line:

```bash
python BehaveAI_classify_track.py \
  --settings projects/my_project/BehaveAI_settings.ini \
  --input video.mp4 \
  --output output
```

Tracking CSV output is always created. Add `--make-vid` to create the detected overlay
video, and use `--motion-skip N` to compare motion-history frames separated by `N`
skipped source frames independently of the normal output `frame_skip`. The settings GUI
provides the same controls as “Motion frame gap” and “Create detected overlay video”.

### Optional PyTorch detector batching

The settings GUI can batch primary-detector inference for offline batch classification.
Enable “Batch PyTorch primary inference” under **Model type** and select a batch size
(default 16). Decoded frames are submitted to each enabled primary detector together,
but motion-history updates, secondary classification, tracking, CSV output, and overlays
are still processed in source-frame order. Existing projects default to unbatched
inference. PyTorch batching and NCNN are mutually exclusive.

### Apple-silicon tracking

Apple-silicon projects can select the PyTorch MPS device by adding this setting to
`BehaveAI_settings.ini`:

```ini
inference_backend = mps
```

Accepted values are `pytorch`, `mps`, and `ncnn`. The setting applies to primary,
secondary, and head/tail orientation inference in batch and live tracking. MPS can be
combined with primary-detector batching. The settings editor does not currently expose
the backend selector, but it preserves a manually configured `mps` value when saving.
Older projects without `inference_backend` continue to use `use_ncnn` as before.
