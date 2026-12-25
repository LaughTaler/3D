# config.py
import torch
import os

# ==============================================================================
#  General Settings
# ==============================================================================
class General:
    USE_DEVICE = os.environ.get("BL_MESH_DEVICE", "auto")
    if USE_DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA GPU.")
    DEVICE = torch.device(
        "cuda:0" if USE_DEVICE != "cpu" and torch.cuda.is_available() else "cpu"
    )


# ==============================================================================
#  File Paths
# ==============================================================================
class Files:
    INPUT_VTK = os.environ.get("BL_MESH_INPUT", "inputs/e24.vtk")
    # Shared outputs/inputs
    MODEL_SAVE = "old/pinn_model_3d.pth"
    GEOMETRY_SAVE = "old/geometry_data_3d.npz"
    #for hash 
    MODEL_SAVE_HASH = "hash/pinn_model_3d.pth"
    GEOMETRY_SAVE_HASH = "hash/geometry_data_3d.npz"

    # Visualization and final output
    BOUNDARY_VIZ = "old/boundary_conditions_3d.vtk"
    SOLUTION_VIZ = "old/pinn_solution_3d.vtk"
    FINAL_PRISM_MESH = "old/pinn_prism_mesh_3d.vtk"
    #for hash
    BOUNDARY_VIZ_HASH = "hash/boundary_conditions_3d.vtk"
    SOLUTION_VIZ_HASH = "hash/pinn_solution_3d.vtk"
    FINAL_PRISM_MESH_HASH = "hash/pinn_prism_mesh_3d.vtk"

# ==============================================================================
#  PINN Model & Physics Definition (Shared between training and generation)
# ==============================================================================
class PINN:
    # The original MLP configuration lives in baseline/config.py.
    MODEL_TYPE = os.environ.get("BL_MESH_MODEL", "HashGrid")
    HASH_NUM_LEVELS = 16       # 哈希网格层级数 (论文建议 16)
    HASH_BASE_RES = 16         # 最粗层分辨率
    #HASH_MAX_RES = 2048        # 最细层分辨率 (根据场景复杂度可调整)
    HASH_MAX_RES = 512
    HASH_LOG2_SIZE = 19        # 哈希表大小 2^19 (约50万条目，显存占用小)
    HASH_FEATURES = 2          # 每层特征维度 (通常为 2)
    
    # --- 通用参数 ---
    # Parameters for the distance weighting function f(d)
    # The formula is: u_hat = HYBRID * source_normal + f(d) * unit_network_output
    F_D_FACTOR = 1.0
    EXP_DECAY_RATE = 45.0
    HYBRID = 0.1


class ConcaveReference:
    ENABLED = True
    # Distances along the wall graph, as fractions of total design travel.
    CORE_FRACTION = 0.225
    OUTER_FRACTION = 0.83


class ConvexReference:
    ENABLED = True
    # Wall-graph distance from all columns of a validated fan strip.
    OUTER_FRACTION = 0.83


class Training:
    LR_HASH_EMBEDDING = 3e-3
    LR_HASH_NET = 1e-3
    EPOCHS = 93750  # 0.8 * EPOCHS Adam updates, as in baseline
    # V2 samples continuous positions on new WEDGE side edges at every step.
    DOMAIN_BATCH_SIZE = 4096
    DOMAIN_NEAR_FRACTION = 0.5   # bias half the draws to the designed total height
    DISTANCE_INTERVALS = 16      # training-only distance interpolation per side edge
    DOMAIN_CHECK_POINTS = 4096
    DOMAIN_CHECK_EVERY = 1000
    LAMBDA_DOMAIN_DIR = 0.25
    # V6 uses four losses only. Fan angles and progress are post-run metrics.
    FEATURE_DIR_WEIGHT = 0.1    # relative to 1.0 on smooth vertices
    NUM_INNER_BOUNDARY_POINTS = 10000
    OUTER_BATCH_RATIO = 0.125
    OUTER_BATCH_MIN = 1024
    OUTER_BATCH_MAX = 16384
    OUTER_FEATURE_FRACTION = 0.25
    FEATURE_ANGLE_DEG = 15.0
    LAMBDA_BC_OUTER = 1.0
    LAMBDA_BC_INNER = 0.1
    # Dimensionless six-neighbor mean deviation on unit directions.
    # This weight is not comparable to baseline's squared Laplacian weight.
    LAMBDA_SMOOTH = 0.05


class TargetReference:
    MARGIN = 0.22
    RADIUS = 12.0  # original input units, same as the F6 geometry trial


class MeshGeneration:
    NUM_LAYERS = 15
    # V6 reference masks, sampling range and comparison region remain fixed.
    REFERENCE_LAYERS = 25
    #FIRST_LAYER_THICKNESS = 0.00001
    FIRST_LAYER_THICKNESS = 0.00005
    #FIRST_LAYER_THICKNESS = 0.005
    #GROWTH_RATE = 1.2
    GROWTH_RATE = 1.15

    # Optional local hi correction during generation. All are disabled by default.
    ENABLE_COLLISION_HI_SHRINK = False
    ENABLE_HI_SHRINK_NORMAL_SMOOTHING = False
    HI_SMOOTHING_CAN_CHANGE_HI = False

    # Parameters used only when the switches above are enabled.
    HI_SHRINK_MAX_ITERATIONS = 15
    HI_SHRINK_SAFETY_FACTOR = 0.85
    HI_SHRINK_MIN_RATIO = 0.05
    HI_SMOOTHING_ITERS = 1
    HI_SMOOTHING_FACTOR = 0.20
    HI_SHRINK_RAY_BATCH_SIZE = 512
    HI_SHRINK_USE_ACTIVE_SET = True
    HI_SHRINK_DEBUG_CSV = "hash/hi_shrink_debug.csv"
