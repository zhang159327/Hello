# =============================================================================
# 脚本总览（批量处理 Siena 等脑电数据集）
# -----------------------------------------------------------------------------
# 功能简述：
#   1）从 raw_data 下每个病人文件夹（如 PN00）读取 txt 发作清单；
#   2）容错解析时间与文件名后，按清单找到对应 EDF；
#   3）将每条记录切分为「发作段」与「非发作段」（发作前后均为正常），
#       再按固定时长（window_second 秒）切成不重叠样本；
#   4）将同一病人所有样本与标签合并，保存为 output_path 下的 PNxx.pt。
#
# 设计要点：
#   - 同一 EDF 只加载一次：先把发作按 edf_path 分组，再循环切片（大文件省时）。
#   - parse_time_flexible / resolve_edf_path：减轻标注 txt 格式脏、文件名写错的问题。
#   - 跨日、标注略超出 EDF 时长：用 to_positive_seconds 与索引裁剪兜底。
#
# 依赖：mne（读 EDF）、torch（存 .pt）、numpy（数组）。
# =============================================================================

# 导入需要的 Python 库
import mne  # 用于读取 EDF 等脑电文件的库，专门处理脑电图数据
import torch  # 用于保存为.pt 格式文件，这是 PyTorch 深度学习框架使用的文件格式
import numpy as np  # 用于数组和矩阵计算，处理数值数据的核心库
import os  # 用于文件和文件夹操作，比如创建文件夹、检查文件是否存在等
from datetime import datetime  # 用于解析时间字符串并计算时间差，处理时间相关的操作
import gc  # 垃圾回收模块，用于手动释放内存（读完大 EDF 后及时释放）
import warnings  # 警告模块，用于抑制不必要的警告信息（mne 读文件时常有提示）
import re  # 正则模块，用于从脏文本中提取时间/文件名

# -------------------------- 小白唯一可能要改的地方 --------------------------
# 你的文件夹路径，如果你是按教程建的，就不用改！
# Windows 路径注意用 / 不要用 \ （斜杠方向很重要）
raw_data_path = "D:/dianxian_data/raw_data"  # 原始 EDF 和标注 txt 所在的根目录文件夹路径
output_path = "D:/dianxian_data/output_pt"    # 处理后生成的 .pt 文件保存目录文件夹路径
window_second = 5  # 固定窗口长度（秒），每个样本为 5 秒的数据片段
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# 输出目录：若不存在则递归创建，避免 torch.save 时报错
# -----------------------------------------------------------------------------
# 1. 自动创建输出文件夹（如果不存在则创建）
# 检查 output_path 指定的文件夹是否存在
if not os.path.exists(output_path):  # 如果文件夹不存在
    os.makedirs(output_path)  # 创建这个文件夹（包括中间需要的各级文件夹）


# -----------------------------------------------------------------------------
# 标注 txt 解析前的工具函数
# -----------------------------------------------------------------------------

# 2. 读取 txt 标注文件，提取所有发作时间并统一成秒（相对于记录开始）
def parse_time_flexible(time_text):#读时间文件的
    """从脏字符串中提取 HH.MM.SS 时间，兼容 ':'、多余空格、附加说明文本。"""
    # 去掉所有空白，并把冒号统一成点号，便于正则匹配「时.分.秒」
    cleaned = re.sub(r"\s+", "", time_text.replace(":", "."))
    # 匹配 1～2 位数字的时、分、秒（数据集标注多为 HH.MM.SS）
    match = re.search(r"(\d{1,2})\.(\d{1,2})\.(\d{1,2})", cleaned)#先匹配正则表达式再捕捉时间字符，cleaned指向上一行清洗后的字符
    if not match:
        return None #如果没有找到对象 返回none
    hh, mm, ss = map(int, match.groups())#赋值捕获的时间
    # 非法时间直接丢弃该字段（后续整条发作若缺字段会被过滤）
    if hh > 23 or mm > 59 or ss > 59:
        return None
    # 统一位宽后交给 strptime，得到「仅时间」的 datetime（日期部分无意义，只算差值）
    return datetime.strptime(f"{hh:02d}.{mm:02d}.{ss:02d}", "%H.%M.%S")#f-string 格式化，将时分秒统一为 2 位数字，HMS分别提示格式为小时分钟


def to_positive_seconds(start_dt, end_dt):
    """处理跨天：如果 end 小于 start，则视为次日并加 24 小时。"""
    # 标注里常见「记录从夜间到次日」，纯时间相比会得到负秒数
    delta_sec = (end_dt - start_dt).total_seconds()#total_seconds() 用于变成可以计算的时间
    if delta_sec < 0:
        delta_sec += 24 * 3600
    return delta_sec


def normalize_edf_name(name):
    """
    规范化 EDF 文件名，修复常见拼写问题。
    例如：PNO6-1.edf -> PN06-1.edf，PN11-.edf 在后续匹配阶段兜底。
    """
    if not name:
        return ""
    n = name.strip()#移除换行符等
    n = re.sub(r"\s+", "", n)
    # 扩展名统一成小写 .edf，避免大小写不一致
    n = re.sub(r"(?i)\.EDF$", ".edf", n)
    # 常见笔误：字母 O 写成数字 0，这里把 PNO6 纠正为 PN06（按需可继续扩展规则）
    return n


def resolve_edf_path(patient_dir, edf_name, edf_files):#该部分用于多途径确认路径并导出
    """
    用多种策略在病人目录里解析 EDF 路径，适配 txt 文件名错误/不完整情况。
    返回绝对路径或 None。
    """
    if not edf_files:
        return None

    # 小写键 -> 磁盘上真实文件名（保留原始大小写用于 join）
    edf_map = {f.lower(): f for f in edf_files}#遍历所有文件名并标准化
    base_map = {os.path.splitext(f)[0].lower(): f for f in edf_files}#去掉所有edf文件的扩展名splitext是在分割文件名

    target = normalize_edf_name(edf_name)#标准化edf文件名
    if not target:
        return None#如果没有找到对象 返回none
    target_lower = target.lower()#将文件名转换为小写，转小写的目标文件名

    # 1) 完全匹配文件名
    if target_lower in edf_map:
        return os.path.join(patient_dir, edf_map[target_lower])#返回文件的绝对路径

    # 2) 匹配去扩展名
    target_base = os.path.splitext(target_lower)[0]#去掉文件名中的扩展名
    if target_base in base_map:
        return os.path.join(patient_dir, base_map[target_base])#返回文件的绝对路径

    # 3) 容错：txt 写成 PN11-.edf 这类，尝试用前缀匹配唯一文件
    rough = target_base.replace("-", "")#去掉文件名中的连字符
    candidates = [
        f for f in edf_files
        if rough in os.path.splitext(f.lower())[0].replace("-", "")
    ]
    if len(candidates) == 1:
        return os.path.join(patient_dir, candidates[0])

    # 4) 仅有一个 EDF 时直接使用（该病人只有一单时最稳妥的兜底）
    if len(edf_files) == 1:
        return os.path.join(patient_dir, edf_files[0])

    return None


def read_seizure_txt(txt_path):  # 定义一个函数，参数 txt_path 是标注文件的路径
    """
    解析标注 txt 文件，返回包含每次发作信息的列表。
    每个发作字典包含：
      - file_name: 对应的 edf 文件名
      - reg_start/reg_end: 记录的开始/结束时间（datetime）
      - seizure_start/seizure_end: 发作开始/结束时间（datetime）
      - reg_start_sec/reg_end_sec/seizure_start_sec/seizure_end_sec: 上面时间的相对秒数（以 reg_start 为基准）
    """
    seizure_list = []  # 创建一个空列表，用来存放所有发作的信息
    # 忽略编码错误，按行读取 txt 文件
    with open(txt_path, 'r', encoding='utf-8', errors='ignore') as f:  # 打开文件，使用 UTF-8 编码，遇到无法识别的字符就忽略
        lines = f.readlines()  # 读取文件的所有行，存到一个列表中

    current_seizure = {}  # 创建一个空字典，用来临时存放当前正在处理的这一次发作的信息
    for line in lines:  # 逐行遍历文件中的每一行
        line = line.strip()  # 去掉行首和行尾的空白字符（空格、换行符等）
        # 每个新发作块以 "Seizure n" 开头（n 是发作编号）
        if line.startswith("Seizure n"):  # 如果这一行以"Seizure n"开头
            if current_seizure:  # 如果 current_seizure 字典不为空（说明已经收集了一次发作的信息）
                seizure_list.append(current_seizure)  # 把这次发作的信息添加到发作列表中
            current_seizure = {}  # 重置 current_seizure 为空字典，准备记录下一次发作的信息
        elif line.startswith("File name:"):  # 如果这一行以"File name:"开头
            # 提取文件名（可能包含扩展名），冒号后面的部分就是文件名
            current_seizure["file_name"] = normalize_edf_name(line.split(":", 1)[-1].strip())  # 用冒号分割字符串，取最后一部分并做规范化
        elif line.startswith("Registration start time:"):  # 如果这一行以"Registration start time:"开头
            # 格式示例 "HH.MM.SS" -> 解析为 datetime（日期不重要，只用时间差）
            current_seizure["reg_start"] = parse_time_flexible(line.split(":", 1)[-1].strip())
        elif line.startswith("Registration end time:"):  # 如果这一行以"Registration end time:"开头
            current_seizure["reg_end"] = parse_time_flexible(line.split(":", 1)[-1].strip())
        elif line.startswith("Seizure start time:"):  # 如果这一行以"Seizure start time:"开头
            current_seizure["seizure_start"] = parse_time_flexible(line.split(":", 1)[-1].strip())
        elif line.startswith("Seizure end time:"):  # 如果这一行以"Seizure end time:"开头
            current_seizure["seizure_end"] = parse_time_flexible(line.split(":", 1)[-1].strip())
    # 循环结束后，最后一块发作信息也要追加到列表中
    if current_seizure:  # 如果 current_seizure 字典不为空
        seizure_list.append(current_seizure)  # 把最后一次发作的信息添加到列表中

    # 把时间转成秒数（相对于记录开始 reg_start）
    valid_seizures = []
    for sz in seizure_list:  # 遍历发作列表中的每一次发作
        required_keys = ["file_name", "reg_start", "reg_end", "seizure_start", "seizure_end"]
        # 任一字段解析失败则整条跳过，避免后面 KeyError 或错误切片
        if not all(k in sz and sz[k] is not None for k in required_keys):
            print(f"文件{sz['file_name']}的标注信息不完整，跳过")
            continue

        sz["reg_start_sec"] = 0  # reg_start 相对于自身就是 0 秒（作为参考起点）
        # reg_end_sec 为记录总时长（秒），即记录结束时间减去开始时间
        sz["reg_end_sec"] = to_positive_seconds(sz["reg_start"], sz["reg_end"])  # 计算时间差并转换为秒
        # 发作开始/结束点相对于记录开始的秒数（浮点数，可能有小数）
        sz["seizure_start_sec"] = to_positive_seconds(sz["reg_start"], sz["seizure_start"])  # 发作开始时间减去记录开始时间，得到相对秒数
        sz["seizure_end_sec"] = to_positive_seconds(sz["reg_start"], sz["seizure_end"])  # 发作结束时间减去记录开始时间，得到相对秒数
        valid_seizures.append(sz)

    return valid_seizures  # 返回有效发作信息的列表


# -----------------------------------------------------------------------------
# 样本切分与保存
# -----------------------------------------------------------------------------

# 3. 把连续数据按固定窗口切成样本（例如每 5 秒一个样本）
def split_to_samples(data, label, sfreq, window_sec=5):  # 分割edf ，切数据并分组定义函数，参数：data(数据), label(标签), sfreq(采样率), window_sec(窗口长度，默认 5 秒)
    """
    参数：
      - data: np.array，形状 (n_channels, n_timepoints)，即 (通道数，时间点数)
      - label: 整数，样本标签（0 正常，1 发作）
      - sfreq: 采样率（Hz），每秒采集多少个数据点
      - window_sec: 窗口长度（秒）
    返回：
      - samples: np.array，形状 (n_samples, n_channels, window_size)，即 (样本数，通道数，窗口大小)
      - labels: np.array，形状 (n_samples,)，即 (样本数,)
    说明：
      - 采用不重叠切分：从 0 开始每 window_size 移动一次，直到剩余不足一个窗口
    """
    window_size = int(window_sec * sfreq)  # 窗口的采样点数 = 窗口秒数 × 采样率（每秒的点数）
    samples = []  # 创建一个空列表，用来存放切分后的样本
    labels = []  # 创建一个空列表，用来存放每个样本对应的标签
    total_length = data.shape[1]  # 一个通道的时间长度总时间点数，data.shape[1] 获取数据的第 2 维长度（时间维度）

    # 以步长为 window_size 进行切片，保证不重叠
    # range(起始，终止，步长)：从 0 开始，每次跳 window_size 个点，直到剩余数据不足一个窗口
    # +1：保证若末尾刚好剩一整窗，也会被取到
    for i in range(0, total_length - window_size + 1, window_size):  # i 是当前窗口的起始位置
        sample = data[:, i:i+window_size]  # 取所有通道（:）上对应时间段（i 到 i+window_size）的数据
        samples.append(sample)  # 把这个样本添加到样本列表中
        labels.append(label)  # 把这个样本的标签添加到标签列表中（同一段数据的标签相同）

    return np.array(samples, dtype=np.float32), np.array(labels)  # 将列表转换为 numpy 数组并返回，使用 float32 类型


# 4. 保存为 pt 文件，文件中包含 data 和 label 两个键
def save_to_pt(samples, labels, save_path):  # 定义函数，参数：samples(样本), labels(标签), save_path(保存路径)
    """
    将样本和标签转换为 torch.Tensor 并保存为 .pt 文件。
    labels 被 reshape 为 (-1,1)，方便后续训练使用。
    """
    save_dict = {  # 创建一个字典，包含两个键值对
        "data": torch.tensor(samples, dtype=torch.float32),  # 将样本转换为 torch 张量，数据类型为 32 位浮点数（float32 占用内存是 float64 的一半）
        "label": torch.tensor(labels, dtype=torch.long).reshape(-1, 1)  # 将标签转换为 torch 张量，数据类型为长整型，然后 reshape 成列向量（-1 表示自动计算行数，1 表示 1 列）
    }
    torch.save(save_dict, save_path)  # 将字典保存为 .pt 文件
    print(f"成功保存文件：{save_path}")  # 打印成功消息，显示保存的文件路径


# =============================================================================
# 主程序：遍历 raw_data 下每个病人目录
# =============================================================================
# -------------------------- 主程序：开始处理所有病人 --------------------------
# 获取原始数据目录下所有病人文件夹（假设每个子文件夹为一个病人）
# os.listdir(raw_data_path) 列出目录下的所有文件和文件夹
# os.path.join(raw_data_path, f) 拼接完整路径
# os.path.isdir() 检查是否为文件夹
# 最终只保留文件夹名称
patient_folders = [f for f in os.listdir(raw_data_path) if os.path.isdir(os.path.join(raw_data_path, f))]#整合路径

for patient_folder in patient_folders:  # 遍历每个病人文件夹
    print(f"\n===== 开始处理病人：{patient_folder} =====")  # 打印当前正在处理的病人文件夹名称，\n 表示换行
    # 假设文件夹名类似 PN01，去掉前缀 PN 得到编号（比如 PN01 -> 01）
    patient_id = patient_folder.replace("PN", "")  # 将文件夹名中的"PN"替换为空字符串
    patient_dir = os.path.join(raw_data_path, patient_folder)  # 拼接该病人的完整路径

    # 找到标注 txt 文件（取第一个以 .txt 结尾的文件）
    txt_files = [f for f in os.listdir(patient_dir) if f.endswith(".txt")]  # 列出病人文件夹下所有以.txt 结尾的文件
    if len(txt_files) == 0:  # 如果没有找到 txt 文件
        print(f"病人{patient_id}没有标注文件，跳过")  # 打印提示信息
        continue  # 跳过本次循环，处理下一个病人
    txt_path = os.path.join(patient_dir, txt_files[0])  # 取第一个 txt 文件的完整路径

    # 读取发作信息列表（调用前面定义的 read_seizure_txt 函数）
    seizure_list = read_seizure_txt(txt_path)  # 读取并解析标注文件
    seizure_count = len(seizure_list)  # 统计发作次数（列表中元素的数量）
    print(f"病人{patient_id}共有{seizure_count}次发作")  # 打印该病人的发作次数

    # 如果标注无法解析出有效发作记录，则跳过
    if seizure_count == 0:
        print(f"病人{patient_id}没有可用发作标注，跳过")
        continue  # 跳过该病人，处理下一个

    # 按原始标注发作次数拆分数据，先收集所有正常段和发作段的原始数据片段
    all_normal_data = []  # 列表中每项是 (n_channels, n_timepoints) 的数组，代表正常段（发作前/后）
    all_seizure_data = []  # 每项是发作段对应的数组
    sfreq = None  # 采样率，后续从 edf 中读取并统一使用（初始化为 None）

    # 列出当前病人目录下全部 EDF，供 resolve_edf_path 做映射
    edf_files = [f for f in os.listdir(patient_dir) if f.lower().endswith(".edf")]
    # 先按 EDF 分组，避免同一个大 EDF 重复读取（PN10 会明显提速）
    seizures_by_edf = {}#字典，键是edf文件路径，值是发作信息列表
    for sz in seizure_list:
        edf_name = sz["file_name"]
        edf_path = resolve_edf_path(patient_dir, edf_name, edf_files)
        if edf_path is None or not os.path.exists(edf_path):
            print(f"找不到文件{edf_name}，跳过")
            继续
        # 同一物理路径对应多条发作时，value 为列表
        seizures_by_edf.setdefault(edf_path, []).append(sz)#

    for edf_path, edf_seizures in seizures_by_edf.items():#读该病人的所有edf
        # 读取 EDF 文件，preload=True 将数据加载到内存以便后续处理
        try:
            with warnings.catch_warnings():#忽略警告
                warnings.simplefilter("ignore")#忽略警告
                raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
        except:#读取失败
            print(f"读取{os.path.basename(edf_path)}失败，跳过")
            继续

        # 记录采样率（Hz），以第一个成功读取文件为准
        if sfreq is None:
            sfreq = raw.info['sfreq']#一个循环记录一个edf的频率
        data = raw.get_data().astype(np.float32)#读取循环一个edf数据并转换为float32类型
        n_timepoints = data.shape[1]#一个循环记录一个edf的数据点数

        # 在同一个 EDF 内切分多个发作区间
        for sz in edf_seizures:#遍历该edf的所有发作
            sz_start_sec = sz["seizure_start_sec"]#一个循环记录一个edf的开始时间
            sz_end_sec = sz["seizure_end_sec"]#一个循环记录一个edf的结束时间
            # 由「相对记录开始的秒数」× 采样率得到样本点下标（整数截断）
            sz_start_idx = int(sz_start_sec * sfreq)#一个循环记录一个edf的开始时间对应的样本点下标
            sz_end_idx = int(sz_end_sec * sfreq)#一个循环记录一个edf的结束时间对应的样本点下标

            # 索引裁剪：兼容 txt 标注超出记录长度的情况
            sz_start_idx = max(0, min(sz_start_idx, n_timepoints))
            sz_end_idx = max(0, min(sz_end_idx, n_timepoints))

            # 如果索引合法且非空，则提取发作段
            if sz_end_idx > sz_start_idx:
                seizure_data = data[:, sz_start_idx:sz_end_idx]
                all_seizure_data.append(seizure_data)

            # 正常段为发作前和发作后的数据片段（可能为空）
            normal_data_before = data[:, :sz_start_idx]#一个循环记录一个edf的开始时间前的数据
            normal_data_after = data[:, sz_end_idx:]#一个循环记录一个edf的结束时间后的数据
            all_normal_data.append(normal_data_before)#一个循环记录一个edf的开始时间前的数据添加到all_normal_data列表中
            all_normal_data.append(normal_data_after)#一个循环记录一个edf的结束时间后的数据添加到all_normal_data列表中

        # 该 EDF 所有发作处理完后再释放内存
        del raw, data
gc.收集()

    # 如果任一类数据为空，则该病人数据不足，跳过
    if len(all_normal_data) == 0 or len(all_seizure_data) == 0:  # 如果正常数据或发作数据任一为空
        print(f"病人{patient_id}数据不足，跳过")  # 打印提示信息
        continue  # 跳过该病人

    # 将各段沿时间轴拼接成大块数据，便于统一切窗（axis=1 表示时间维度拼接）
    # 注意：使用 float32 类型以减少内存占用（原始 EDF 数据通常是 float64）
    print(f"准备拼接 - 正常数据段数：{len(all_normal_data)}, 发作数据段数：{len(all_seizure_data)}")  # 打印数据段数量
    all_normal_data = np.concatenate(all_normal_data, axis=1).astype(np.float32)  # 将所有正常数据片段沿时间轴（第 2 维）拼接成一个大数据块，并转换为 float32
    all_seizure_data = np.concatenate(all_seizure_data, axis=1).astype(np.float32)  # 将所有发作数据片段沿时间轴拼接成一个大数据块，并转换为 float32

    print(f"正常数据形状：{all_normal_data.shape}，数据类型：{all_normal_data.dtype}")  # 打印正常数据的形状和类型，用于调试
    print(f"发作数据形状：{all_seizure_data.shape}，数据类型：{all_seizure_data.dtype}")  # 打印发作数据的形状和类型，用于调试

    # 计算并打印内存占用（float32 每个元素 4 字节）
    normal_mem_mb = all_normal_data.nbytes / (1024 ** 2)  # 正常数据占用内存（MB）
    seizure_mem_mb = all_seizure_data.nbytes / (1024 ** 2)  # 发作数据占用内存（MB）
    print(f"正常数据占用内存：{normal_mem_mb:.2f} MB")
    print(f"发作数据占用内存：{seizure_mem_mb:.2f} MB")

    # 将拼接后的长序列切成固定长度样本（每样本 window_second 秒）
正常样本，正常标签 =全部正常数据,0, 采样频率, 窗口秒数)  
    seizure_samples, seizure_labels = split_to_samples(all_seizure_data, 1, sfreq, window_second)  # 切分发作数据，标签为 1

    # 释放原始数据以节省内存（已经切成样本了，不需要再保留大块数据）
    del all_normal_data, all_seizure_data  # 删除大数组
    gc.collect()  # 强制回收内存（gc 模块已在文件开头导入）

    print(f"切分后正常样本数：{len(normal_samples)}，发作样本数：{len(seizure_samples)}")  # 打印样本数量

    如果 len(normal_samples) == 0 或 len(seizure_samples) == 0:
        print(f"病人{patient_id}切窗后样本不足，跳过保存")
        继续

    # 拼成一个数据集并保存
    samples = np.concatenate([normal_samples, seizure_samples], axis=0).astype(np.float32)
    labels = np.concatenate([normal_labels, seizure_labels], axis=0).astype(np.int64)
    save_path = os.path.join(output_path, f"PN{patient_id}.pt")
    save_to_pt(samples, labels, save_path)

    # 释放样本内存
    删除正常样本、癫痫样本、正常标签、癫痫标签、样本、标签
gc.收集()
