import inspect
import sys

from . import modules as ext_modules

# Ensure ultralytics modules are loaded so we can patch them
# We import them to ensure they are in sys.modules

# List of classes to export and inject
__all__ = [
    'DSConv', 'ChannelAttention', 'SpatialAttention', 'CBAM', 'Concat',
    'AAttn', 'ABlock', 'A2C2f', 'DSBottleneck', 'DSC3k', 'DSC3k2',
    'AdaHyperedgeGen', 'AdaHGConv', 'AdaHGComputation', 'C3AH',
    'FuseModule', 'HyperACE', 'DownsampleConv', 'FullPAD_Tunnel', 'SimAM'
]

# Define which module belongs to which submodule for more precise patching
# This helps when torch.load expects a specific path (e.g. ultralytics.nn.modules.block.DSC3k2)
MODULE_MAPPING = {
    'block': [
        'AAttn', 'ABlock', 'A2C2f', 'DSBottleneck', 'DSC3k', 'DSC3k2',
        'AdaHyperedgeGen', 'AdaHGConv', 'AdaHGComputation', 'C3AH',
        'FuseModule', 'HyperACE', 'DownsampleConv', 'FullPAD_Tunnel', 'SimAM'
    ],
    'conv': [
        'DSConv', 'ChannelAttention', 'SpatialAttention', 'CBAM', 'Concat'
    ]
}


def patch_ultralytics():
    """
    Injects custom modules into ultralytics.nn.modules and ultralytics.nn.tasks
    so they can be resolved during model parsing.
    """
    # print(f"ULTRALYTICS_EXTENSION: Starting runtime patching of ultralytics...")

    # Get references to the actual module objects in sys.modules
    # This is the most robust way to patch exactly what other modules see
    block_module = sys.modules.get('ultralytics.nn.modules.block')
    conv_module = sys.modules.get('ultralytics.nn.modules.conv')
    tasks_module = sys.modules.get('ultralytics.nn.tasks')
    modules_module = sys.modules.get('ultralytics.nn.modules')

    if not block_module:
        print("ULTRALYTICS_EXTENSION: Error - ultralytics.nn.modules.block not loaded! Patching might fail.")

    patched_count = 0
    # Iterate over all members of the extension modules
    for name, obj in inspect.getmembers(ext_modules):
        # Only patch classes that are defined in our modules.py (avoid re-patching imported ones)
        # OR explicitly in our __all__ list
        if inspect.isclass(obj) and name in __all__:

            # 1. Inject into ultralytics.nn.modules (General availability)
            if modules_module:
                setattr(modules_module, name, obj)
                # Update __all__
                if hasattr(modules_module, '__all__') and name not in modules_module.__all__:
                    if isinstance(modules_module.__all__, tuple):
                        modules_module.__all__ = modules_module.__all__ + (name,)
                    elif isinstance(modules_module.__all__, list):
                        modules_module.__all__.append(name)

            # 2. Inject into ultralytics.nn.tasks (CRITICAL for parse_model's eval())
            if tasks_module:
                setattr(tasks_module, name, obj)

            # 3. Inject into specific submodules (block/conv) for pickle compatibility
            if name in MODULE_MAPPING['block']:
                if block_module:
                    setattr(block_module, name, obj)
                    # print(f"  Patched {name} into ultralytics.nn.modules.block")
                    # Update __all__ for block
                    if hasattr(block_module, '__all__') and name not in block_module.__all__:
                        if isinstance(block_module.__all__, tuple):
                            block_module.__all__ = block_module.__all__ + (name,)
                        elif isinstance(block_module.__all__, list):
                            block_module.__all__.append(name)

            if name in MODULE_MAPPING['conv']:
                if conv_module:
                    setattr(conv_module, name, obj)
                    # print(f"  Patched {name} into ultralytics.nn.modules.conv")
                    # Update __all__ for conv
                    if hasattr(conv_module, '__all__') and name not in conv_module.__all__:
                        if isinstance(conv_module.__all__, tuple):
                            conv_module.__all__ = conv_module.__all__ + (name,)
                        elif isinstance(conv_module.__all__, list):
                            conv_module.__all__.append(name)

            patched_count += 1

    # VERIFICATION
    # if block_module:
    #     if hasattr(block_module, 'DSC3k2'):
    #         print(f"ULTRALYTICS_EXTENSION: VERIFIED - ultralytics.nn.modules.block.DSC3k2 exists.")
    #     else:
    #         print(f"ULTRALYTICS_EXTENSION: ERROR - DSC3k2 failed to inject into ultralytics.nn.modules.block!")

    # print(f"ULTRALYTICS_EXTENSION: Successfully patched ultralytics with {patched_count} custom modules.")


# Execute patching on import
patch_ultralytics()
