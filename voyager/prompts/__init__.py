import os.path as _osp
import voyager.utils as U


def load_prompt(prompt):
    package_path = _osp.dirname(_osp.dirname(_osp.abspath(__file__)))
    return U.load_text(f"{package_path}/prompts/{prompt}.txt")
