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
    # --- [新增] 模型选择开关 ---
    # "MLP": 使用原来的多层感知机 (Baseline)
    # "HashGrid": 使用 Instant NGP 风格的多分辨率哈希编码 (New Method)
    MODEL_TYPE = os.environ.get("BL_MESH_MODEL", "HashGrid")
    # --- 1. 原有的 MLP 配置 (MODEL_TYPE="MLP" 时使用) ---
    # Network architecture: Input(x,y,z,d), Output(correction_vx, correction_vy, correction_vz)
    NETWORK_LAYERS = [4, 256, 512, 512, 256, 128, 128, 64, 32, 3]
    FOURIER_EMBED_DIMS = 256
    FOURIER_SCALE = 10.0
    
    # --- 2. [新增] HashGrid 配置 (MODEL_TYPE="HashGrid" 时使用) ---
    HASH_NUM_LEVELS = 16       # 哈希网格层级数 (论文建议 16)
    HASH_BASE_RES = 16         # 最粗层分辨率
    #HASH_MAX_RES = 2048        # 最细层分辨率 (根据场景复杂度可调整)
    HASH_MAX_RES = 512
    HASH_LOG2_SIZE = 19        # 哈希表大小 2^19 (约50万条目，显存占用小)
    HASH_FEATURES = 2          # 每层特征维度 (通常为 2)
    
    # --- 通用参数 ---
    # Parameters for the distance weighting function f(d)
    # The formula is: u_hat = normal + f(d) * network_output
    F_D_FACTOR = 1.0
    K_NEIGHBORS = 20
    
    # EXP_DECAY_RATE = 25
    # HYBRID = 0.05
    # EXP_DECAY_RATE = 20.0
    # HYBRID = 0.1
    # EXP_DECAY_RATE = 50.0
    # HYBRID = 0.05
    EXP_DECAY_RATE = 45.0
    HYBRID = 0.1

# ==============================================================================
#  Training-Specific Parameters
# ==============================================================================
class Training:
    # --- 学习率设置 ---
    LEARNING_RATE = 1e-4      # [原有] MLP 模式下的全局学习率
    
    # [新增] HashGrid 模式下的专用学习率
    # 哈希嵌入层参数通常稀疏更新，需要较大的学习率 (e.g. 1e-2)
    LR_HASH_EMBEDDING = 3e-3  
    # 后接的 Tiny MLP 需要较小的学习率
    LR_HASH_NET = 1e-3        
    
    # 迭代次数
    #EPOCHS = 50000
    EPOCHS = 93750
    #EPOCHS = 106250
    
    # Data sampling
    NUM_DOMAIN_POINTS = 10000
    NUM_OUTTER_BOUNDARY_POINTS = 500
    NUM_INNTER_BOUNDARY_POINTS = 10000

    USE_TETGEN_DOMAIN_POINTS = False
    
    # Loss weighting
    LAMBDA_BC = 1 
    
    # Geometry for training domain
    OUTER_CUBE_HALF_SIDE = 10
    
    # 外层立方体边界损失的权重
    LAMBDA_BC_OUTER = 0.001
    # LAMBDA_BC_OUTER = 1

    # 内层物面边界损失的权重
    LAMBDA_BC_INNER = 1
    LAMBDA_BC_INNER_MAG = 1.0
    
    # [新增] 域内 PDE (物理) 损失权重
    # 对于 HashGrid 方法，必须加上物理约束防止网格震荡
    #LAMBDA_PDE = 0.1 
    # [新增] 平滑项权重 (论文建议增加平滑先验)
    # 这个值通常比较小，例如 1e-4 到 1e-3，防止过度平滑丢失细节
    
    #ablation3

    #LAMBDA_SMOOTH = 0.2
    # LAMBDA_SMOOTH = 0
    #LAMBDA_SMOOTH = 0.001  #initial
    LAMBDA_SMOOTH = 0.05
    # LAMBDA_SMOOTH = 0.1

# ==============================================================================
#  Mesh Generation-Specific Parameters
# ==============================================================================
class MeshGeneration:
    NUM_LAYERS = 25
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
