"""Train your own point segmentation model for scan.model (docs/SCAN_MODEL.md). The Guidance ships the
recipe, not weights or data:

  1. weak labels   weak.py: the primitive fitter for ground, structure and pipe, and a 2D detector's boxes
                   on the scan's panoramas for valves, instruments, pumps and vessels
  2. pretraining   job.py: Sonata self-supervised pretraining (Pointcept, MIT) on your scans
  3. fine-tuning   job.py: Point Transformer V3 semantic segmentation on the weak labels
  4. serving       pidtwin scan model package / deploy (pidtwin.scan.serve), with the job's model.pth
                   and model.json

  pidtwin scan train weak geometric|photo|build ...
  pidtwin scan train role | launch DATASET_DIR | status JOB | logs JOB | fetch JOB -o DIR

CLASSES is the recipe's label set; job.py keeps its own copy, since it runs without pidtwin.
"""
CLASSES = ["ground", "structure", "pipe", "valve", "instrument", "pump", "vessel"]
IGNORE = -1
