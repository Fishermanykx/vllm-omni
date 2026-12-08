# Vidu S3 Ascend draft validation

Synthetic media only. Ascend 950DT with vLLM 0.34. Commit 6b4ef1a3bbf43ab4e77d5f633d7f62a54fe10537 generated the six outputs. Use VIDU_TASK=editing or avatar, VIDU_SP=1, 2 or 4, and run python3 -u /verify/run_mini_suite.py. Mount this directory at /verify and the verified snapshot at /home/weights/Vidu-S3-11808. Set ASCEND_RT_VISIBLE_DEVICES to one device per SP rank. Run python3 /verify/check_draft_media.py after recording exit status zero in draft-<task>-<sp>.exit.

Editing uses two reference images and returns 24 frames. Avatar uses a synthetic 330 Hz tone and returns 25 frames with AAC 48 kHz. Both return 768x768 video at 24 fps. The waveform comparison accounts for the expected 2000-sample lead. This data measures muxing and stream alignment and carries no semantic lip-sync claim.

Candidate 9bc73664ebb959e3466e307198cceab94a1fedfc passed 47 CPU tests and both NPU scripts npu_ops_followup.py and pro_ops_followup.py. Pro TP4 has operator evidence only pending complete model weights.
