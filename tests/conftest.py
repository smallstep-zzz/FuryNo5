import os

# The suite exercises the per-kernel planner on purpose (see export_model's guard).
os.environ.setdefault('FURYNO5_ALLOW_PER_KERNEL', '1')
