"""Minimal policy template: factory(info) -> callable(obs) -> 16-dim target or None.

obs keys:
  obs["state"]    16 floats: left 7 joints, right 7 joints, left gripper width, right gripper width
  obs["images"]   dict of uint8 RGB arrays ("head", "left_wrist", "right_wrist"), present when --render is set
  obs["step"], obs["time_s"]
Returning None ends the episode; the environment then holds the last action for final-hold-seconds.
"""


def make_policy(info):
    # info["instruction"] is the episode's natural-language instruction.
    initial = None

    def policy(obs):
        nonlocal initial
        if initial is None:
            initial = list(obs["state"])
        # Hold the initial joint target. A trained policy returns its next 16-dim action here.
        return initial

    return policy
