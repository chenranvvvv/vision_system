# vision_system/core/io/camera_handler.py
# 文件注释：指定文件路径和用途
import cv2
# 导入 OpenCV 库，用于访问摄像头、图像处理等。
import threading
# 导入 Python 内置的 threading 模块，用于实现多线程操作，以便非阻塞地读取相机数据。
import time
# 导入 time 模块，用于在循环中加入短暂延时，防止过度消耗 CPU。
import queue
# 导入 queue 模块，提供线程安全的队列，常用于线程间通信。在这里用于 MVSDK 回调函数和主线程之间传递图像帧。
from typing import Optional
# 从 typing 模块导入 Optional，用于类型提示，表示一个变量可以是某个类型或者 None。
import numpy as np
# 导入 NumPy 库，用于高效的数值计算，特别是处理图像数据（通常以 numpy 数组形式存储）。
import sys
# 导入 sys 模块，用于修改 Python 解释器的搜索路径。
import traceback # Import traceback for detailed error logging
# 导入 traceback 模块，用于在发生异常时打印详细的堆栈跟踪信息，方便调试。

# Attempt to import MVSDK components
# 尝试导入 MVSDK (海康机器人提供的工业相机 SDK) 组件。
try:
    sys.path.append("../MVSDK") # Adjust path as necessary
    # 将 "../MVSDK" 目录添加到 Python 的模块搜索路径中，这样 import 语句才能找到位于该目录下的 IMVApi 模块。
    # 注意：这里的路径 ".." 表示上级目录。如果运行环境不同，路径可能需要调整。
    from IMVApi import *
    # 从 IMVApi 模块导入所有内容。这通常包含 SDK 提供的各种函数、结构体、枚举等。
    # Define callback function type for MVSDK
    # 为 MVSDK 定义回调函数的类型。
    winfun_ctype = WINFUNCTYPE
    # WINFUNCTYPE 是 ctypes 库中的一个函数，用于定义 Windows 平台上的回调函数类型。
    pFrame = POINTER(IMV_Frame)
    # 创建一个指向 IMV_Frame 结构体的指针类型。回调函数会接收这种类型的指针作为参数。
    FrameInfoCallBack = winfun_ctype(None, pFrame, c_void_p)
    # 定义回调函数的具体类型：返回值为 void (None), 参数为 (pFrame, c_void_p)。
    # MVSDK_AVAILABLE = True
    # 标记 MVSDK 可用性为 True。
    MVSDK_AVAILABLE = True
except ImportError as e:
    # 如果在 try 块中发生 ImportError (即无法导入 IMVApi)，则执行 except 块。
    print(f"MVSDK not available: {e}")
    # 打印错误信息，说明 MVSDK 不可用及其原因。
    MVSDK_AVAILABLE = False
    # 标记 MVSDK 不可用。

    # Define placeholders to avoid errors if MVSDK is missing
    # 如果缺少 MVSDK，则定义一些占位符，以防止代码因找不到这些符号而崩溃。
    class IMV_EInterfaceType:
        # 定义一个模拟的 IMV_EInterfaceType 类。
        interfaceTypeAll = 0
        # 定义一个模拟的枚举值 interfaceTypeAll，并赋值为 0。
    class IMV_OK:
        # 定义一个模拟的 IMV_OK 类。
        pass
    IMV_OK = 0
    # 将 IMV_OK 的值设为 0，模拟 SDK 中的成功返回码。
    IMV_EPixelType = type('IMV_EPixelType', (), {'gvspPixelMono8': 0, 'gvspPixelBGR8': 1})
    # 使用 type() 动态创建一个名为 IMV_EPixelType 的类，并为其添加两个属性 gvspPixelMono8 和 gvspPixelBGR8。
    IMV_EBayerDemosaic = type('IMV_EBayerDemosaic', (), {'demosaicNearestNeighbor': 0})
    # 使用 type() 动态创建一个名为 IMV_EBayerDemosaic 的类，并为其添加一个属性 demosaicNearestNeighbor。

class CameraHandler:
    # 定义 CameraHandler 类。
    """ 相机处理模块 (支持 OpenCV 和 MVSDK)
    负责连接、读取、断开相机，并提供线程安全的图像访问。
    """
    # 类的文档字符串，描述了类的用途。

    def __init__(self):
        # 定义构造函数，初始化 CameraHandler 实例。
        # Common attributes
        # 定义公共属性（适用于 OpenCV 和 MVSDK）。
        self.current_frame: Optional[np.ndarray] = None
        # 存储当前最新的图像帧，类型提示为 numpy 数组或 None。
        self.lock = threading.Lock()
        # 创建一个线程锁对象。用于保护对共享资源 (如 current_frame) 的访问，确保线程安全。
        self.is_running = False
        # 布尔标志，表示相机处理是否正在进行中。
        self.thread: Optional[threading.Thread] = None
        # 存储用于读取图像帧的线程对象，类型提示为 Thread 或 None。
        self.frame_queue = queue.Queue(maxsize=1) # To hold latest frame from SDK
        # 创建一个最大容量为 1 的队列。用于在 MVSDK 回调函数和读取线程之间传递图像帧。maxsize=1 确保队列中只保留最新的一帧。

        # OpenCV attributes
        # 定义仅用于 OpenCV 的属性。
        self.cap_cv2: Optional[cv2.VideoCapture] = None
        # 存储 OpenCV 的 VideoCapture 对象，用于访问 OpenCV 支持的相机。

        # MVSDK attributes
        # 定义仅用于 MVSDK 的属性。
        self.cam_mvsdk = None
        # 存储 MVSDK 的相机对象实例。
        self.image_callback_func = None
        # 存储定义好的回调函数对象，需要保持引用以防被垃圾回收。
        self.device_list = None
        # 存储枚举到的设备列表。
        self.selected_device_idx = -1
        # 记录选中的设备索引。

    def connect_opencv(self, camera_id: int = 0, resolution: tuple = (640, 480)):
        # 定义连接 OpenCV 相机的方法。
        """ 连接 OpenCV 相机
        :param camera_id: 相机ID (默认为 0)
        :param resolution: 相机分辨率 (width, height)
        """
        # 方法的文档字符串，说明参数和功能。

        if self.is_running:
            # 检查相机是否已在运行。
            print("Camera is already running.")
            # 如果正在运行，打印提示信息。
            return False
            # 返回 False 表示连接失败。

        self.cap_cv2 = cv2.VideoCapture(camera_id)
        # 尝试使用指定的 camera_id 创建一个 OpenCV VideoCapture 对象。camera_id 通常代表设备编号 (0, 1, 2...)。

        if not self.cap_cv2.isOpened():
            # 检查 VideoCapture 对象是否成功打开。
            print(f"Failed to open OpenCV camera with ID: {camera_id}")
            # 如果打开失败，打印错误信息。
            return False
            # 返回 False 表示连接失败。

        self.cap_cv2.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
        # 设置相机的宽度。
        self.cap_cv2.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
        # 设置相机的高度。

        self.is_running = True
        # 将运行标志设为 True。
        self.thread = threading.Thread(target=self._read_frames_cv2)
        # 创建一个新的线程，目标函数是 _read_frames_cv2，用于持续读取图像。
        self.thread.daemon = True
        # 将线程设置为守护线程。这意味着当主程序退出时，这个线程也会自动退出。
        self.thread.start()
        # 启动线程。
        print(f"OpenCV Camera connected. ID: {camera_id}, Resolution: {resolution}")
        # 打印连接成功的消息。
        return True
        # 返回 True 表示连接成功。

    def connect_mvsdk(self, device_index: int = 0):
        # 定义连接 MVSDK 相机的方法。
        """ 连接 MVSDK 工业相机
        :param device_index: 在枚举列表中的设备索引 (0-based)
        """
        # 方法的文档字符串。

        if not MVSDK_AVAILABLE:
            # 检查 MVSDK 是否可用。
            print("Error: MVSDK is not available. Cannot connect to industrial camera.")
            # 如果不可用，打印错误信息。
            return False
            # 返回 False。

        if self.is_running:
            # 检查相机是否已在运行。
            print("Camera is already running.")
            return False

        # 1. Enumerate Devices
        # 步骤 1: 枚举设备。
        self.device_list = IMV_DeviceList()
        # 创建一个 IMV_DeviceList 对象来存储设备列表。
        nRet = MvCamera.IMV_EnumDevices(self.device_list, IMV_EInterfaceType.interfaceTypeAll)
        # 调用 SDK 的枚举函数，查找所有类型的设备，并将结果存入 device_list。返回值存储在 nRet 中。
        if nRet != IMV_OK:
            # 检查返回值是否为成功码。
            print(f"Enumeration devices failed! ErrorCode: {nRet}")
            # 如果失败，打印错误信息。
            return False
            # 返回 False。

        if self.device_list.nDevNum == 0:
            # 检查是否找到了设备。
            print("No MVSDK device found!")
            # 如果没有找到，打印错误信息。
            return False
            # 返回 False。

        if device_index >= self.device_list.nDevNum or device_index < 0:
            # 检查请求的设备索引是否有效。
            print(f"Invalid device index {device_index}. Available indices: 0 to {self.device_list.nDevNum - 1}")
            # 如果无效，打印错误信息。
            return False
            # 返回 False。

        self.selected_device_idx = device_index
        # 记录选中的设备索引。
        print(f"Found {self.device_list.nDevNum} device(s). Connecting to index {device_index}...")
        # 打印找到的设备数量和即将连接的索引。

        # 2. Create Handle
        # 步骤 2: 创建句柄。
        self.cam_mvsdk = MvCamera()
        # 创建一个 MvCamera 对象实例。
        nRet = self.cam_mvsdk.IMV_CreateHandle(IMV_ECreateHandleMode.modeByIndex, byref(c_void_p(self.selected_device_idx)))
        # 调用 SDK 函数，根据索引创建相机句柄。byref(c_void_p(...)) 用于传递 C 风格的指针。
        if nRet != IMV_OK:
            print(f"Create handle failed! ErrorCode: {nRet}")
            return False

        # 3. Open Camera
        # 步骤 3: 打开相机。
        nRet = self.cam_mvsdk.IMV_Open()
        # 调用 SDK 函数打开相机。
        if nRet != IMV_OK:
            print(f"Open camera failed! ErrorCode: {nRet}")
            return False

        # 4. Set Acquisition Mode (Optional)
        # 步骤 4: 设置采集模式 (可选)。
        try:
            self.cam_mvsdk.IMV_SetEnumFeatureSymbol("AcquisitionMode", "Continuous")
            # 尝试将采集模式设置为连续采集。
        except Exception as e:
            # 如果设置失败 (例如特征不存在)，捕获异常。
            print(f"Warning: Could not set acquisition mode: {e}")

        # 5. Define and Attach Callback
        # 步骤 5: 定义并附加回调函数。
        # Define the callback function inside the method to capture 'self'
        # 在方法内部定义回调函数，以便它可以捕获外部作用域的 'self'。
        def image_callback_mvsdk(pFrame, pUser):
            # 定义回调函数。pFrame 是指向图像帧数据的指针，pUser 是用户定义的数据指针 (在此未使用)。
            if pFrame is None or not self.is_running:
                # 检查帧指针是否有效，以及相机是否仍在运行。
                return
                # 如果无效或已停止，则直接返回。

            frame = cast(pFrame, POINTER(IMV_Frame)).contents
            # 将 pFrame 指针转换为 IMV_Frame 指针，并获取其内容。cast 是 ctypes 的函数，用于类型转换。
            try: # --- ADD TRY-CATCH BLOCK ---
                # 开始一个 try 块，以捕获处理帧数据时可能出现的异常。
                width = frame.frameInfo.width
                # 从帧信息中获取图像宽度。
                height = frame.frameInfo.height
                # 从帧信息中获取图像高度。
                pixel_format = frame.frameInfo.pixelFormat
                # 从帧信息中获取像素格式。

                # --- Process Image Data ---
                # --- 处理图像数据 ---
                if pixel_format == IMV_EPixelType.gvspPixelMono8:
                    # 检查像素格式是否为 Mono8 (单通道灰度图)。
                    # Handle Mono8 format
                    # 处理 Mono8 格式。
                    img_data_ptr = cast(frame.pData, POINTER(c_ubyte * (width * height)))
                    # 将帧的原始数据指针 pData 转换为指向 (width * height) 个 unsigned char (c_ubyte) 的数组指针。
                    if img_data_ptr:
                        # 检查指针是否有效。
                        img_data = np.frombuffer(img_data_ptr.contents, dtype=np.uint8)
                        # 将内存缓冲区的内容转换为 NumPy 数组。
                        cvImage = img_data.reshape((height, width))
                        # 将一维数组重塑为二维灰度图像。
                        cvImage = cv2.cvtColor(cvImage, cv2.COLOR_GRAY2BGR)
                        # 将灰度图像转换为 BGR 三通道格式，以便与其他部分代码兼容。
                    else:
                        print("Error: Failed to get pointer for Mono8 data.")
                        # 如果指针无效，打印错误。
                        return
                        # 返回。
                else:
                    # Handle other formats (e.g., BGR8, BayerRG8)
                    # 处理其他格式 (如 BGR8, BayerRG8 等)。
                    # Calculate destination buffer size for BGR output
                    # 计算输出 BGR 图像所需的缓冲区大小。
                    dst_size = width * height * 3
                    pDstBuf = (c_ubyte * dst_size)()
                    # 创建一个足够大的字节数组作为目标缓冲区。

                    # Setup PixelConvertParam struct
                    # 设置 IMV_PixelConvertParam 结构体参数。
                    stParam = IMV_PixelConvertParam()
                    # 创建结构体实例。
                    memset(byref(stParam), 0, sizeof(stParam))
                    # 将结构体的所有字节清零。
                    stParam.nWidth = width
                    # 设置宽度。
                    stParam.nHeight = height
                    # 设置高度。
                    stParam.ePixelFormat = pixel_format
                    # 设置源像素格式。
                    stParam.pSrcData = cast(frame.pData, POINTER(c_ubyte)) # Ensure correct pointer type
                    # 设置源数据指针。确保指针类型正确。
                    stParam.nSrcDataLen = frame.frameInfo.size
                    # 设置源数据长度。
                    stParam.nPaddingX = frame.frameInfo.paddingX
                    # 设置 X 方向填充。
                    stParam.nPaddingY = frame.frameInfo.paddingY
                    # 设置 Y 方向填充。
                    stParam.eBayerDemosaic = IMV_EBayerDemosaic.demosaicNearestNeighbor
                    # 设置 Bayer 去马赛克算法。
                    stParam.eDstPixelFormat = IMV_EPixelType.gvspPixelBGR8
                    # 设置目标像素格式为 BGR8。
                    stParam.pDstBuf = pDstBuf
                    # 设置目标缓冲区指针。
                    stParam.nDstBufSize = dst_size
                    # 设置目标缓冲区大小。

                    # Perform pixel format conversion
                    # 执行像素格式转换。
                    nRet_convert = self.cam_mvsdk.IMV_PixelConvert(stParam)
                    # 调用 SDK 的像素转换函数。
                    if nRet_convert != IMV_OK:
                        # 检查转换是否成功。
                        print(f"Pixel conversion failed! ErrorCode: {nRet_convert}")
                        # 如果失败，打印错误。
                        return
                        # 返回。

                    # Convert the converted data to numpy array
                    # 将转换后的数据转换为 numpy 数组。
                    img_data = np.frombuffer(pDstBuf, dtype=np.uint8)
                    # 从目标缓冲区创建 numpy 数组。
                    cvImage = img_data.reshape((height, width, 3))
                    # 重塑为三维 BGR 图像数组。

                # --- Put Image into Queue ---
                # --- 将图像放入队列 ---
                try:
                    self.frame_queue.put_nowait(cvImage.copy()) # Copy image data
                    # 将图像数据的副本放入队列。copy() 确保后续对 cvImage 的修改不会影响队列中的数据。
                except queue.Full:
                    # 如果队列满了 (put_nowait 非阻塞，如果满则抛出 Full 异常)。
                    # Drop frame if queue is full to keep up with stream
                    # 如果队列满了，则丢弃这一帧，以跟上数据流的速度。
                    pass # Silently drop the frame
                    # 什么都不做，静默地丢弃帧。

            except Exception as e:
                # 捕获在处理帧数据过程中发生的任何异常。
                # Catch any exception during frame processing to prevent callback crash
                print(f"Error in MVSDK callback: {e}")
                # 打印错误信息。
                print(traceback.format_exc()) # Print detailed traceback
                # 打印详细的堆栈跟踪。
            finally:
                # 无论是否发生异常，都要执行 finally 块。
                # --- MUST release the frame after processing ---
                self.cam_mvsdk.IMV_ReleaseFrame(frame)
                # 必须在处理完帧后释放它，这是 SDK 的要求，否则可能导致内存泄漏或资源耗尽。

        # Keep a reference to the callback function object
        # 保持对回调函数对象的引用。
        self.image_callback_func = FrameInfoCallBack(image_callback_mvsdk)
        # 将 Python 函数包装成 C 风格的回调函数对象，并保存引用。
        nRet = self.cam_mvsdk.IMV_AttachGrabbing(self.image_callback_func, None)
        # 将回调函数附加到相机对象，这样当新帧到达时，SDK 会调用这个函数。
        if nRet != IMV_OK:
            print(f"Attach grabbing failed! ErrorCode: {nRet}")
            self._cleanup_mvsdk()
            return False

        # 6. Start Grabbing
        # 步骤 6: 开始采集。
        nRet = self.cam_mvsdk.IMV_StartGrabbing()
        # 调用 SDK 函数开始采集图像。
        if nRet != IMV_OK:
            print(f"Start grabbing failed! ErrorCode: {nRet}")
            self._cleanup_mvsdk()
            return False

        # 7. Start a thread to read from the queue and update current_frame
        # 步骤 7: 启动一个线程从队列读取图像并更新 current_frame。
        self.is_running = True
        # 设置运行标志。
        self.thread = threading.Thread(target=self._read_frames_mvsdk_queue)
        # 创建一个新线程，目标函数是 _read_frames_mvsdk_queue。
        self.thread.daemon = True
        # 设置为守护线程。
        self.thread.start()
        # 启动线程。
        print(f"MVSDK Camera connected successfully. Index: {device_index}")
        # 打印连接成功信息。
        return True
        # 返回 True。

    def _read_frames_mvsdk_queue(self):
        # 定义用于从 MVSDK 队列读取图像的私有方法。
        """ Internal loop for MVSDK: reads frames from the queue filled by the callback and updates the current_frame attribute.
        """
        # 方法的文档字符串。

        while self.is_running:
            # 只要相机正在运行，就持续循环。
            try:
                img = self.frame_queue.get(timeout=0.1) # Timeout to allow loop exit check
                # 从队列中获取图像。timeout=0.1 表示最多等待 0.1 秒，如果超时则抛出 Empty 异常。
                # 这样可以在没有新帧时检查 self.is_running，允许线程退出。
                with self.lock:
                    # 获取线程锁，确保对 current_frame 的写入是线程安全的。
                    self.current_frame = img
                    # 更新 current_frame。
            except queue.Empty:
                # 如果队列为空（get 超时），则继续下一次循环。
                continue

    def _read_frames_cv2(self):
        # 定义用于从 OpenCV VideoCapture 读取图像的私有方法。
        """ Internal loop for OpenCV: reads frames directly from VideoCapture and updates the current_frame attribute.
        """
        # 方法的文档字符串。

        while self.is_running:
            # 只要相机正在运行，就持续循环。
            if self.cap_cv2 and self.cap_cv2.isOpened():
                # 检查 cap_cv2 对象是否存在且已打开。
                ret, frame = self.cap_cv2.read()
                # 从相机读取一帧。ret 是布尔值，表示是否成功读取；frame 是图像数据。
                if ret:
                    # 如果成功读取了帧。
                    with self.lock:
                        # 获取线程锁。
                        self.current_frame = frame
                        # 更新 current_frame。
                else:
                    # 如果读取失败。
                    print("Failed to read frame from OpenCV camera.")
                    # 打印错误信息。
                    break
                    # 跳出循环。
            time.sleep(0.01) # Small delay to prevent excessive CPU usage
            # 休眠一小段时间，防止空转占用过多 CPU。

    def disconnect(self):
        # 定义断开相机连接的方法。
        """ 断开相机连接 (通用方法)
        """
        # 方法的文档字符串。

        if not self.is_running:
            # 检查相机是否正在运行。
            print("Camera is not running.")
            # 如果未运行，打印提示信息。
            return
            # 返回。

        self.is_running = False
        # 将运行标志设为 False。
        if self.thread:
            # 检查线程对象是否存在。
            self.thread.join()
            # 等待线程结束。

        if self.cap_cv2:
            # 检查是否使用的是 OpenCV。
            self._cleanup_opencv()
            # 调用清理 OpenCV 的方法。
        if self.cam_mvsdk:
            # 检查是否使用的是 MVSDK。
            self._cleanup_mvsdk()
            # 调用清理 MVSDK 的方法。

        print("Camera disconnected.")
        # 打印断开连接信息。

    def _cleanup_opencv(self):
        # 定义清理 OpenCV 资源的私有方法。
        if self.cap_cv2:
            # 检查 cap_cv2 是否存在。
            self.cap_cv2.release()
            # 释放 VideoCapture 资源。
            self.cap_cv2 = None
            # 将 cap_cv2 设为 None。

    def _cleanup_mvsdk(self):
        # 定义清理 MVSDK 资源的私有方法。
        if self.cam_mvsdk:
            # 检查 cam_mvsdk 是否存在。
            self.cam_mvsdk.IMV_StopGrabbing()
            # 停止采集。
            self.cam_mvsdk.IMV_Close()
            # 关闭相机。
            self.cam_mvsdk.IMV_DestroyHandle()
            # 销毁句柄。
            self.cam_mvsdk = None
            # 将 cam_mvsdk 设为 None。
        self.device_list = None
        # 清理设备列表。
        self.image_callback_func = None # Allow callback object to be garbage collected
        # 清理回调函数引用，允许其被垃圾回收。

    def get_latest_frame(self) -> Optional[np.ndarray]:
        # 定义获取最新图像帧的方法。
        """ 获取最新一帧图像 (线程安全)
        :return: 最新的numpy数组图像，如果无图像则返回None
        """
        # 方法的文档字符串。

        with self.lock:
            # 获取线程锁，确保对 current_frame 的读取是线程安全的。
            if self.current_frame is not None:
                # 检查 current_frame 是否为空。
                return self.current_frame.copy()
                # 返回 current_frame 的副本。
            else:
                return None
                # 返回 None。

    def is_connected(self) -> bool:
        # 定义检查相机是否已连接的方法。
        """ 检查相机是否已连接 """
        # 方法的文档字符串。

        return self.is_running and (self.cap_cv2 is not None or self.cam_mvsdk is not None)
        # 返回运行标志为 True，并且至少有一个相机对象 (cap_cv2 或 cam_mvsdk) 存在。

    def list_mvsdk_devices(self):
        # 定义枚举并列出 MVSDK 可用设备的方法。
        """ 枚举并打印可用的 MVSDK 设备信息 """
        # 方法的文档字符串。

        if not MVSDK_AVAILABLE:
            # 检查 MVSDK 是否可用。
            print("Error: MVSDK is not available.")
            # 如果不可用，打印错误信息。
            return
            # 返回。

        device_list = IMV_DeviceList()
        # 创建一个 IMV_DeviceList 对象。
        nRet = MvCamera.IMV_EnumDevices(device_list, IMV_EInterfaceType.interfaceTypeAll)
        # 枚举设备。
        if nRet != IMV_OK:
            # 检查枚举是否成功。
            print(f"Enumeration devices failed! ErrorCode: {nRet}")
            # 如果失败，打印错误信息。
            return
            # 返回。

        if device_list.nDevNum == 0:
            # 检查是否找到设备。
            print("No MVSDK device found!")
            # 如果没有找到，打印信息。
            return
            # 返回。

        print("Idx Type Vendor Model S/N DeviceUserID IP Address")
        # 打印表头。
        print("-" * 96)
        # 打印分隔线。
        for i in range(device_list.nDevNum):
            # 遍历找到的每个设备。
            dev = device_list.pDevInfo[i]
            # 获取第 i 个设备的信息。
            vendor = ''.join(chr(c) for c in dev.vendorName if c != 0)
            # 将 vendorName (字节数组) 转换为字符串，过滤掉 null 字符。
            model = ''.join(chr(c) for c in dev.modelName if c != 0)
            # 将 modelName 转换为字符串。
            sn = ''.join(chr(c) for c in dev.serialNumber if c != 0)
            # 将 serialNumber 转换为字符串。
            uid = ''.join(chr(c) for c in dev.cameraName if c != 0)
            # 将 cameraName 转换为字符串。
            ip = ''.join(chr(c) for c in dev.DeviceSpecificInfo.gigeDeviceInfo.ipAddress if c != 0)
            # 将 ipAddress 转换为字符串。
            cam_type = "Gige" if dev.nCameraType == typeGigeCamera else "U3V"
            # 根据相机类型判断是 GigE 还是 USB3 Vision。
            print(f"[{i+1}] {cam_type:<6} {vendor:<18} {model:<14} {sn:<18} {uid:<15} {ip}")
            # 格式化并打印设备信息。
