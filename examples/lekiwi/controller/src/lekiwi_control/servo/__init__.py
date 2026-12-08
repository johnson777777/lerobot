"""Visual-servo mission for the real LeKiwi (no seat table): find an item, grab it, bring it to its box, repeat.

servo/config.py   settings (configs/servo.yaml): YOLO classes, pixel goals from Maxwell-HSU/lekiwi-comp, speeds
servo/detector.py OWLv2 (default) or YOLO, by `detector` in configs/servo.yaml
servo/yolo.py     YOLOv8 detector (SHINE676767/lekiwi-yolo)
servo/vision.py   pure helpers: detections, floor positions, sorted filter, image Jacobian, snapshots
servo/servo.py    look / approach / pixel servo on a LiveCirclePort
servo/mission.py  the loop: scan -> approach -> wrist servo -> VLA grab -> box -> front servo -> VLA place -> centre
scripts/run_servo.py runs it (--check: read-only perception check, no motion)
"""
