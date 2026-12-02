"""Training utilities.

Step 1: ``loop.fit`` (generic trainer), ``adapters`` (window mode / profile-sequence mode),
``schedule`` (LR schedules), ``early_stop`` (composite score), ``seed`` (seeding, device), ``logging``
(run artefact convention), ``fold_data`` (fold loading + de-glitch), ``anchors`` (step-1 anchor runners).
Step 2b: ``sfan_runner`` (profile-sequence training of the SFAN family with the composite loss,
both init protocols, run artefacts and learned constants).
"""
