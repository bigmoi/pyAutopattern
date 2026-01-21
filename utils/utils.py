import importlib
import copy
from typing import Union, Iterable


def instantiate_from_config(config, extra_args=None):
    # 根据配置字典实例化对象。
    if extra_args is not None:
        full_params = copy.deepcopy(config['params'])
        full_params.update(extra_args)
    else:
        full_params = config.get("params", dict())
    if not "target" in config:
        raise KeyError("Expected key `target` to instantiate.")
    return get_obj_from_str(config["target"])(**full_params)


def get_obj_from_str(string, reload=False):
    module, cls = string.rsplit(".", 1)
    if reload:
        module_imp = importlib.import_module(module)
        importlib.reload(module_imp)
    return getattr(importlib.import_module(module, package=None), cls)
