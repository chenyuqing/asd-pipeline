import sys, time, os, tqdm, torch, argparse, glob, subprocess, warnings, cv2, pickle, numpy, pdb, math, python_speech_features

from scipy import signal
from shutil import rmtree
from scipy.io import wavfile
from scipy.interpolate import interp1d
from sklearn.metrics import accuracy_score, f1_score

from scenedetect.video_manager import VideoManager
from scenedetect.scene_manager import SceneManager
from scenedetect.frame_timecode import FrameTimecode
from scenedetect.stats_manager import StatsManager
from scenedetect.detectors import ContentDetector

from ASD import ASD

warnings.filterwarnings("ignore")
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


def default_device():
	if torch.backends.mps.is_available():
		return 'mps'
	elif torch.cuda.is_available():
		return 'cuda'
	return 'cpu'

parser = argparse.ArgumentParser(description = "Columbia ASD Evaluation")

parser.add_argument('--videoName',             type=str, default="col",   help='Demo video name')
parser.add_argument('--videoFolder',           type=str, default="colDataPath",  help='Path for inputs, tmps and outputs')
parser.add_argument('--pretrainModel',         type=str, default=os.path.join(ROOT_DIR, "weight/pretrain_AVA.model"),   help='Path for the pretrained model')
parser.add_argument('--device',                type=str, default=default_device(), help='Inference device: cpu, mps, or cuda')
parser.add_argument('--detectorDevice',        type=str, default=None, help='Face detector device override')
parser.add_argument('--asdDevice',             type=str, default=None, help='ASD model device override')
parser.add_argument('--detectorBackend',       type=str, default='s3fd', help='Face detector backend: s3fd or opencv-cascade')

parser.add_argument('--nDataLoaderThread',     type=int,   default=4,   help='Number of workers')
parser.add_argument('--facedetScale',          type=float, default=0.25, help='Scale factor for face detection, the frames will be scale to 0.25 orig')
parser.add_argument('--faceDetStride',         type=int,   default=2,    help='Run face detection every N frames and reuse boxes between detections')
parser.add_argument('--minTrack',              type=int,   default=10,   help='Number of min frames for each shot')
parser.add_argument('--numFailedDet',          type=int,   default=10,   help='Number of missed detections allowed before tracking is stopped')
parser.add_argument('--minFaceSize',           type=int,   default=1,    help='Minimum face size in pixels')
parser.add_argument('--cropScale',             type=float, default=0.40, help='Scale bounding box')

parser.add_argument('--start',                 type=float, default=0.0,   help='The start time of the video in seconds')
parser.add_argument('--duration',              type=float, default=0.0,  help='The duration of the video in seconds, when set as 0, will extract the whole video')
parser.add_argument('--stage',                 type=str, default='', help='Run a single pipeline stage')
parser.add_argument('--skipClean',             dest='skipClean', action='store_true', help='Reuse existing output directory without deleting it first')

parser.add_argument('--evalCol',               dest='evalCol', action='store_true', help='Evaluate on Columbia dataset')
parser.add_argument('--colSavePath',           type=str, default="/colDataPath",  help='Path for inputs, tmps and outputs')

args = parser.parse_args()


if args.evalCol == True:
	# The process is: 1. download video and labels(I have modified the format of labels to make it easiler for using)
	# 	              2. extract audio, extract video frames
	#                 3. scend detection, face detection and face tracking
	#                 4. active speaker detection for the detected face clips
	#                 5. use iou to find the identity of each face clips, compute the F1 results
	# The step 1 to 3 will take some time (That is one-time process). It depends on your cpu and gpu speed. For reference, I used 1.5 hour
	# The step 4 and 5 need less than 10 minutes
	# Need about 20G space finally
	# ```
	args.videoName = 'col'
	args.videoFolder = args.colSavePath
	args.savePath = os.path.join(args.videoFolder, args.videoName)
	args.videoPath = os.path.join(args.videoFolder, args.videoName + '.mp4')
	args.duration = 0
	if os.path.isfile(args.videoPath) == False:  # Download video
		link = 'https://www.youtube.com/watch?v=6GzxbrO0DHM&t=2s'
		cmd = "youtube-dl -f best -o %s '%s'"%(args.videoPath, link)
		output = subprocess.call(cmd, shell=True, stdout=None)
	if os.path.isdir(args.videoFolder + '/col_labels') == False: # Download label
		link = "1Tto5JBt6NsEOLFRWzyZEeV6kCCddc6wv"
		cmd = "gdown --id %s -O %s"%(link, args.videoFolder + '/col_labels.tar.gz')
		subprocess.call(cmd, shell=True, stdout=None)
		cmd = "tar -xzvf %s -C %s"%(args.videoFolder + '/col_labels.tar.gz', args.videoFolder)
		subprocess.call(cmd, shell=True, stdout=None)
		os.remove(args.videoFolder + '/col_labels.tar.gz')	
else:
	args.videoPath = glob.glob(os.path.join(args.videoFolder, args.videoName + '.*'))[0]
	args.savePath = os.path.join(args.videoFolder, args.videoName)

VALID_STAGES = (
	'extract_video',
	'extract_audio',
	'extract_frames',
	'detect_scenes',
	'detect_faces',
	'track_faces',
	'crop_tracks',
	'score_asd',
	'render_overlay',
)


def prepare_runtime_paths(args):
	# 统一初始化运行时目录路径，避免每个阶段重复拼接目录。
	args.pyaviPath = os.path.join(args.savePath, 'pyavi')
	args.pyframesPath = os.path.join(args.savePath, 'pyframes')
	args.pyworkPath = os.path.join(args.savePath, 'pywork')
	args.pycropPath = os.path.join(args.savePath, 'pycrop')
	args.videoFilePath = os.path.join(args.pyaviPath, 'video.avi')
	args.audioFilePath = os.path.join(args.pyaviPath, 'audio.wav')
	return args


def prepare_runtime_dirs(args, clean = False):
	# 根据是否 clean 决定是否清空输出目录，并确保阶段目录存在。
	prepare_runtime_paths(args)
	if clean and os.path.exists(args.savePath):
		rmtree(args.savePath)
	os.makedirs(args.pyaviPath, exist_ok = True)
	os.makedirs(args.pyframesPath, exist_ok = True)
	os.makedirs(args.pyworkPath, exist_ok = True)
	os.makedirs(args.pycropPath, exist_ok = True)
	return args


def load_pickle(path):
	# 统一读取 pckl 工件，供阶段恢复复用。
	with open(path, 'rb') as fil:
		return pickle.load(fil)


def extract_video_stage(args):
	# 提取输入窗口视频，产物是 pyavi/video.avi。
	if args.duration == 0:
		command = ("ffmpeg -y -i %s -qscale:v 2 -threads %d -async 1 -r 25 %s -loglevel panic" % \
			(args.videoPath, args.nDataLoaderThread, args.videoFilePath))
	else:
		command = ("ffmpeg -y -i %s -qscale:v 2 -threads %d -ss %.3f -to %.3f -async 1 -r 25 %s -loglevel panic" % \
			(args.videoPath, args.nDataLoaderThread, args.start, args.start + args.duration, args.videoFilePath))
	subprocess.call(command, shell=True, stdout=None)
	sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S") + " Extract the video and save in %s \r\n" %(args.videoFilePath))


def extract_audio_stage(args):
	# 从窗口视频提取单声道 16k 音频。
	command = ("ffmpeg -y -i %s -qscale:a 0 -ac 1 -vn -threads %d -ar 16000 %s -loglevel panic" % \
		(args.videoFilePath, args.nDataLoaderThread, args.audioFilePath))
	subprocess.call(command, shell=True, stdout=None)
	sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S") + " Extract the audio and save in %s \r\n" %(args.audioFilePath))


def extract_frames_stage(args):
	# 把窗口视频导出成逐帧 jpg，供后续检测和可视化使用。
	command = ("ffmpeg -y -i %s -qscale:v 2 -threads %d -f image2 %s -loglevel panic" % \
		(args.videoFilePath, args.nDataLoaderThread, os.path.join(args.pyframesPath, '%06d.jpg')))
	subprocess.call(command, shell=True, stdout=None)
	sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S") + " Extract the frames and save in %s \r\n" %(args.pyframesPath))


def detect_scenes_stage(args):
	# 运行场景切分，并把结果写入 scene.pckl。
	scene = scene_detect(args)
	sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S") + " Scene detection and save in %s \r\n" %(args.pyworkPath))
	return scene


def detect_faces_stage(args):
	# 运行人脸检测，并把逐帧检测结果写入 faces.pckl。
	faces = inference_video(args)
	sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S") + " Face detection and save in %s \r\n" %(args.pyworkPath))
	return faces


def track_faces_stage(args, scene = None, faces = None):
	# 基于 scene 与 faces 生成原始轨迹，并新增 raw_tracks.pckl 作为阶段恢复工件。
	if scene is None:
		scene = load_pickle(os.path.join(args.pyworkPath, 'scene.pckl'))
	if faces is None:
		faces = load_pickle(os.path.join(args.pyworkPath, 'faces.pckl'))
	allTracks = []
	for shot in scene:
		if shot[1].frame_num - shot[0].frame_num >= args.minTrack:
			allTracks.extend(track_shot(args, faces[shot[0].frame_num:shot[1].frame_num]))
	savePath = os.path.join(args.pyworkPath, 'raw_tracks.pckl')
	with open(savePath, 'wb') as fil:
		pickle.dump(allTracks, fil)
	sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S") + " Face track and detected %d tracks \r\n" %len(allTracks))
	return allTracks


def crop_tracks_stage(args, allTracks = None):
	# 从 raw_tracks.pckl 恢复原始轨迹，裁切出每个说话候选的人脸音视频片段。
	if allTracks is None:
		allTracks = load_pickle(os.path.join(args.pyworkPath, 'raw_tracks.pckl'))
	vidTracks = []
	for ii, track in tqdm.tqdm(enumerate(allTracks), total = len(allTracks)):
		vidTracks.append(crop_video(args, track, os.path.join(args.pycropPath, '%05d'%ii)))
	savePath = os.path.join(args.pyworkPath, 'tracks.pckl')
	with open(savePath, 'wb') as fil:
		pickle.dump(vidTracks, fil)
	sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S") + " Face Crop and saved in %s tracks \r\n" %args.pycropPath)
	return vidTracks


def score_asd_stage(args, vidTracks = None):
	# 对 pycrop 目录下的每个候选轨迹运行 ASD 打分，并写入 scores.pckl。
	if vidTracks is None:
		vidTracks = load_pickle(os.path.join(args.pyworkPath, 'tracks.pckl'))
	files = glob.glob("%s/*.avi"%args.pycropPath)
	files.sort()
	scores = evaluate_network(files, args)
	savePath = os.path.join(args.pyworkPath, 'scores.pckl')
	with open(savePath, 'wb') as fil:
		pickle.dump(scores, fil)
	sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S") + " Scores extracted and saved in %s \r\n" %args.pyworkPath)
	return scores


def render_overlay_stage(args, vidTracks = None, scores = None):
	# 使用 tracks 与 scores 渲染最终 overlay 视频。
	if vidTracks is None:
		vidTracks = load_pickle(os.path.join(args.pyworkPath, 'tracks.pckl'))
	if scores is None:
		scores = load_pickle(os.path.join(args.pyworkPath, 'scores.pckl'))
	visualization(vidTracks, scores, args)


def run_stage(args, stage):
	# 单阶段入口：供外层 pipeline 编排器逐阶段调用。
	prepare_runtime_dirs(args, clean = False)
	if stage == 'extract_video':
		extract_video_stage(args)
	elif stage == 'extract_audio':
		extract_audio_stage(args)
	elif stage == 'extract_frames':
		extract_frames_stage(args)
	elif stage == 'detect_scenes':
		detect_scenes_stage(args)
	elif stage == 'detect_faces':
		detect_faces_stage(args)
	elif stage == 'track_faces':
		track_faces_stage(args)
	elif stage == 'crop_tracks':
		crop_tracks_stage(args)
	elif stage == 'score_asd':
		score_asd_stage(args)
	elif stage == 'render_overlay':
		render_overlay_stage(args)
	else:
		raise ValueError(f'Unsupported stage: {stage}')

def scene_detect(args):
	# CPU: Scene detection, output is the list of each shot's time duration
	videoManager = VideoManager([args.videoFilePath])
	statsManager = StatsManager()
	sceneManager = SceneManager(statsManager)
	sceneManager.add_detector(ContentDetector())
	baseTimecode = videoManager.get_base_timecode()
	videoManager.set_downscale_factor()
	videoManager.start()
	sceneManager.detect_scenes(frame_source = videoManager)
	sceneList = sceneManager.get_scene_list(baseTimecode)
	savePath = os.path.join(args.pyworkPath, 'scene.pckl')
	if sceneList == []:
		sceneList = [(videoManager.get_base_timecode(),videoManager.get_current_timecode())]
	with open(savePath, 'wb') as fil:
		pickle.dump(sceneList, fil)
		sys.stderr.write('%s - scenes detected %d\n'%(args.videoFilePath, len(sceneList)))
	return sceneList

def inference_video(args):
	# GPU: Face detection, output is the list contains the face location and score in this frame
	detector_backend = args.detectorBackend.lower().strip()
	detectorDevice = args.detectorDevice or args.device
	DET = None
	if detector_backend == 's3fd':
		# 懒加载 S3FD，避免在使用 opencv-cascade 时强依赖 torchvision。
		from model.faceDetector.s3fd import S3FD
		DET = S3FD(device=detectorDevice)
	elif detector_backend != 'opencv-cascade':
		raise ValueError(f'Unsupported detector backend: {args.detectorBackend}')
	flist = glob.glob(os.path.join(args.pyframesPath, '*.jpg'))
	flist.sort()
	dets = []
	last_frame_dets = []
	cascade_detectors = _load_opencv_face_cascades() if detector_backend == 'opencv-cascade' else None
	for fidx, fname in enumerate(flist):
		image = cv2.imread(fname)
		imageNumpy = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
		should_detect = (fidx % max(1, args.faceDetStride) == 0) or len(last_frame_dets) == 0
		if should_detect:
			if detector_backend == 's3fd':
				bboxes = DET.detect_faces(imageNumpy, conf_th=0.9, scales=[args.facedetScale])
			else:
				bboxes = _detect_faces_opencv(image, cascade_detectors)
			last_frame_dets = [
				bbox.copy() for bbox in bboxes
				if (bbox[2] - bbox[0]) > 1 and (bbox[3] - bbox[1]) > 1
			]
			bboxes = last_frame_dets
		else:
			bboxes = last_frame_dets
		dets.append([])
		for bbox in bboxes:
		  dets[-1].append({'frame':fidx, 'bbox':(bbox[:-1]).tolist(), 'conf':bbox[-1]}) # dets has the frames info, bbox info, conf info
		sys.stderr.write('%s-%05d; %d dets\r' % (args.videoFilePath, fidx, len(dets[-1])))
	savePath = os.path.join(args.pyworkPath,'faces.pckl')
	with open(savePath, 'wb') as fil:
		pickle.dump(dets, fil)
	return dets


def _load_opencv_face_cascades():
	cascade_dir = cv2.data.haarcascades
	paths = [
		(cascade_dir + 'haarcascade_frontalface_default.xml', False),
		(cascade_dir + 'haarcascade_frontalface_alt2.xml', False),
		(cascade_dir + 'haarcascade_profileface.xml', False),
		(cascade_dir + 'haarcascade_profileface.xml', True),
	]
	detectors = []
	for path, mirror in paths:
		classifier = cv2.CascadeClassifier(path)
		if classifier.empty():
			continue
		detectors.append((classifier, mirror))
	return detectors


def _detect_faces_opencv(image, cascade_detectors):
	if not cascade_detectors:
		return []
	gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
	frame_h, frame_w = gray.shape[:2]
	detections = []
	for classifier, mirror in cascade_detectors:
		scan = gray if mirror == False else cv2.flip(gray, 1)
		boxes = classifier.detectMultiScale(
			scan,
			scaleFactor = 1.1,
			minNeighbors = 5,
			minSize = (max(24, args.minFaceSize), max(24, args.minFaceSize)),
		)
		for (x, y, w, h) in boxes:
			if mirror == True:
				x = frame_w - x - w
			x1 = float(x)
			y1 = float(y)
			x2 = float(x + w)
			y2 = float(y + h)
			detections.append(numpy.array([x1, y1, x2, y2, 0.95], dtype=numpy.float32))
	if len(detections) == 0:
		return []
	return numpy.stack(detections)

def bb_intersection_over_union(boxA, boxB, evalCol = False):
	# CPU: IOU Function to calculate overlap between two image
	xA = max(boxA[0], boxB[0])
	yA = max(boxA[1], boxB[1])
	xB = min(boxA[2], boxB[2])
	yB = min(boxA[3], boxB[3])
	interArea = max(0, xB - xA) * max(0, yB - yA)
	boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
	boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
	if boxAArea <= 0 or boxBArea <= 0:
		return 0.0
	if evalCol == True:
		iou = interArea / float(boxAArea)
	else:
		denominator = float(boxAArea + boxBArea - interArea)
		if denominator <= 0:
			return 0.0
		iou = interArea / denominator
	return iou

def track_shot(args, sceneFaces):
	# CPU: Face tracking
	iouThres  = 0.5     # Minimum IOU between consecutive face detections
	tracks    = []
	while True:
		track     = []
		for frameFaces in sceneFaces:
			for face in frameFaces:
				if track == []:
					track.append(face)
					frameFaces.remove(face)
				elif face['frame'] - track[-1]['frame'] <= args.numFailedDet:
					iou = bb_intersection_over_union(face['bbox'], track[-1]['bbox'])
					if iou > iouThres:
						track.append(face)
						frameFaces.remove(face)
						continue
				else:
					break
		if track == []:
			break
		elif len(track) > args.minTrack:
			frameNum    = numpy.array([ f['frame'] for f in track ])
			bboxes      = numpy.array([numpy.array(f['bbox']) for f in track])
			frameI      = numpy.arange(frameNum[0],frameNum[-1]+1)
			bboxesI    = []
			for ij in range(0,4):
				interpfn  = interp1d(frameNum, bboxes[:,ij])
				bboxesI.append(interpfn(frameI))
			bboxesI  = numpy.stack(bboxesI, axis=1)
			if max(numpy.mean(bboxesI[:,2]-bboxesI[:,0]), numpy.mean(bboxesI[:,3]-bboxesI[:,1])) > args.minFaceSize:
				tracks.append({'frame':frameI,'bbox':bboxesI})
	return tracks

def crop_video(args, track, cropFile):
	# CPU: crop the face clips
	flist = glob.glob(os.path.join(args.pyframesPath, '*.jpg')) # Read the frames
	flist.sort()
	vOut = cv2.VideoWriter(cropFile + 't.avi', cv2.VideoWriter_fourcc(*'XVID'), 25, (224,224))# Write video
	dets = {'x':[], 'y':[], 's':[]}
	for det in track['bbox']: # Read the tracks
		dets['s'].append(max((det[3]-det[1]), (det[2]-det[0]))/2) 
		dets['y'].append((det[1]+det[3])/2) # crop center x 
		dets['x'].append((det[0]+det[2])/2) # crop center y
	dets['s'] = signal.medfilt(dets['s'], kernel_size=13)  # Smooth detections 
	dets['x'] = signal.medfilt(dets['x'], kernel_size=13)
	dets['y'] = signal.medfilt(dets['y'], kernel_size=13)
	for fidx, frame in enumerate(track['frame']):
		cs  = args.cropScale
		bs  = dets['s'][fidx]   # Detection box size
		bsi = int(bs * (1 + 2 * cs))  # Pad videos by this amount 
		if frame < 0 or frame >= len(flist):
			# 防御性跳过非法帧索引，保持输出长度稳定。
			vOut.write(numpy.full((224, 224, 3), 110, dtype=numpy.uint8))
			continue
		image = cv2.imread(flist[frame])
		if image is None:
			# 防御性兜底：读帧失败时写入灰底帧，避免 resize 崩溃。
			vOut.write(numpy.full((224, 224, 3), 110, dtype=numpy.uint8))
			continue
		frame = numpy.pad(image, ((bsi,bsi), (bsi,bsi), (0, 0)), 'constant', constant_values=(110, 110))
		my  = dets['y'][fidx] + bsi  # BBox center Y
		mx  = dets['x'][fidx] + bsi  # BBox center X
		y1 = max(0, int(my-bs))
		y2 = min(frame.shape[0], int(my+bs*(1+2*cs)))
		x1 = max(0, int(mx-bs*(1+cs)))
		x2 = min(frame.shape[1], int(mx+bs*(1+cs)))
		face = frame[y1:y2, x1:x2]
		if face.size == 0 or face.shape[0] == 0 or face.shape[1] == 0:
			# 边界裁剪为空时写入灰底帧，保证后续 ASD 阶段可继续运行。
			vOut.write(numpy.full((224, 224, 3), 110, dtype=numpy.uint8))
			continue
		vOut.write(cv2.resize(face, (224, 224)))
	audioTmp    = cropFile + '.wav'
	audioStart  = (track['frame'][0]) / 25
	audioEnd    = (track['frame'][-1]+1) / 25
	vOut.release()
	command = ("ffmpeg -y -i %s -async 1 -ac 1 -vn -acodec pcm_s16le -ar 16000 -threads %d -ss %.3f -to %.3f %s -loglevel panic" % \
		      (args.audioFilePath, args.nDataLoaderThread, audioStart, audioEnd, audioTmp)) 
	output = subprocess.call(command, shell=True, stdout=None) # Crop audio file
	_, audio = wavfile.read(audioTmp)
	command = ("ffmpeg -y -i %st.avi -i %s -threads %d -c:v copy -c:a copy %s.avi -loglevel panic" % \
			  (cropFile, audioTmp, args.nDataLoaderThread, cropFile)) # Combine audio and video file
	output = subprocess.call(command, shell=True, stdout=None)
	os.remove(cropFile + 't.avi')
	return {'track':track, 'proc_track':dets}

def extract_MFCC(file, outPath):
	# CPU: extract mfcc
	sr, audio = wavfile.read(file)
	mfcc = python_speech_features.mfcc(audio,sr) # (N_frames, 13)   [1s = 100 frames]
	featuresPath = os.path.join(outPath, file.split('/')[-1].replace('.wav', '.npy'))
	numpy.save(featuresPath, mfcc)

def evaluate_network(files, args):
	# GPU: active speaker detection by pretrained model
	asdDevice = args.asdDevice or args.device
	s = ASD(device=asdDevice)
	s.loadParameters(args.pretrainModel)
	sys.stderr.write("Model %s loaded from previous state! \r\n"%args.pretrainModel)
	s.eval()
	allScores = []
	# durationSet = {1,2,4,6} # To make the result more reliable
	durationSet = {1,1,1,2,2,2,3,3,4,5,6} # Use this line can get more reliable result
	for file in tqdm.tqdm(files, total = len(files)):
		fileName = os.path.splitext(file.split('/')[-1])[0] # Load audio and video
		_, audio = wavfile.read(os.path.join(args.pycropPath, fileName + '.wav'))
		audioFeature = python_speech_features.mfcc(audio, 16000, numcep = 13, winlen = 0.025, winstep = 0.010)
		video = cv2.VideoCapture(os.path.join(args.pycropPath, fileName + '.avi'))
		videoFeature = []
		while video.isOpened():
			ret, frames = video.read()
			if ret == True:
				face = cv2.cvtColor(frames, cv2.COLOR_BGR2GRAY)
				face = cv2.resize(face, (224,224))
				face = face[int(112-(112/2)):int(112+(112/2)), int(112-(112/2)):int(112+(112/2))]
				videoFeature.append(face)
			else:
				break
		video.release()
		videoFeature = numpy.array(videoFeature)
		length = min((audioFeature.shape[0] - audioFeature.shape[0] % 4) / 100, videoFeature.shape[0])
		audioFeature = audioFeature[:int(round(length * 100)),:]
		videoFeature = videoFeature[:int(round(length * 25)),:,:]
		allScore = [] # Evaluation use model
		for duration in durationSet:
			batchSize = int(math.ceil(length / duration))
			scores = []
			with torch.no_grad():
				for i in range(batchSize):
					inputA = torch.FloatTensor(audioFeature[i * duration * 100:(i+1) * duration * 100,:]).unsqueeze(0).to(s.device)
					inputV = torch.FloatTensor(videoFeature[i * duration * 25: (i+1) * duration * 25,:,:]).unsqueeze(0).to(s.device)
					embedA = s.model.forward_audio_frontend(inputA)
					embedV = s.model.forward_visual_frontend(inputV)	
					out = s.model.forward_audio_visual_backend(embedA, embedV)
					score = s.lossAV.forward(out, labels = None)
					scores.extend(score)
			allScore.append(scores)
		allScore = numpy.round((numpy.mean(numpy.array(allScore), axis = 0)), 1).astype(float)
		allScores.append(allScore)	
	return allScores

def visualization(tracks, scores, args):
	# CPU: visulize the result for video format
	flist = glob.glob(os.path.join(args.pyframesPath, '*.jpg'))
	flist.sort()
	faces = [[] for i in range(len(flist))]
	for tidx, track in enumerate(tracks):
		score = scores[tidx]
		for fidx, frame in enumerate(track['track']['frame'].tolist()):
			s = score[max(fidx - 2, 0): min(fidx + 3, len(score) - 1)] # average smoothing
			s = numpy.mean(s)
			faces[frame].append({'track':tidx, 'score':float(s),'s':track['proc_track']['s'][fidx], 'x':track['proc_track']['x'][fidx], 'y':track['proc_track']['y'][fidx]})
	firstImage = cv2.imread(flist[0])
	fw = firstImage.shape[1]
	fh = firstImage.shape[0]
	vOut = cv2.VideoWriter(os.path.join(args.pyaviPath, 'video_only.avi'), cv2.VideoWriter_fourcc(*'XVID'), 25, (fw,fh))
	colorDict = {0: 0, 1: 255}
	for fidx, fname in tqdm.tqdm(enumerate(flist), total = len(flist)):
		image = cv2.imread(fname)
		for face in faces[fidx]:
			clr = colorDict[int((face['score'] >= 0))]
			txt = round(face['score'], 1)
			cv2.rectangle(image, (int(face['x']-face['s']), int(face['y']-face['s'])), (int(face['x']+face['s']), int(face['y']+face['s'])),(0,clr,255-clr),10)
			cv2.putText(image,'%s'%(txt), (int(face['x']-face['s']), int(face['y']-face['s'])), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,clr,255-clr),5)
		vOut.write(image)
	vOut.release()
	command = ("ffmpeg -y -i %s -i %s -threads %d -c:v copy -c:a copy %s -loglevel panic" % \
		(os.path.join(args.pyaviPath, 'video_only.avi'), os.path.join(args.pyaviPath, 'audio.wav'), \
		args.nDataLoaderThread, os.path.join(args.pyaviPath,'video_out.avi'))) 
	output = subprocess.call(command, shell=True, stdout=None)

def evaluate_col_ASD(tracks, scores, args):
	txtPath = args.videoFolder + '/col_labels/fusion/*.txt' # Load labels
	predictionSet = {}
	for name in {'long', 'bell', 'boll', 'lieb', 'sick', 'abbas'}:
		predictionSet[name] = [[],[]]
	dictGT = {}
	txtFiles = glob.glob("%s"%txtPath)
	for file in txtFiles:
		lines = open(file).read().splitlines()
		idName = file.split('/')[-1][:-4]
		for line in lines:
			data = line.split('\t')
			frame = int(int(data[0]) / 29.97 * 25)
			x1 = int(data[1])
			y1 = int(data[2])
			x2 = int(data[1]) + int(data[3])
			y2 = int(data[2]) + int(data[3])
			gt = int(data[4])
			if frame in dictGT:
				dictGT[frame].append([x1,y1,x2,y2,gt,idName])
			else:
				dictGT[frame] = [[x1,y1,x2,y2,gt,idName]]	
	flist = glob.glob(os.path.join(args.pyframesPath, '*.jpg')) # Load files
	flist.sort()
	faces = [[] for i in range(len(flist))]
	for tidx, track in enumerate(tracks):
		score = scores[tidx]				
		for fidx, frame in enumerate(track['track']['frame'].tolist()):
			s = numpy.mean(score[max(fidx - 2, 0): min(fidx + 3, len(score) - 1)]) # average smoothing
			faces[frame].append({'track':tidx, 'score':float(s),'s':track['proc_track']['s'][fidx], 'x':track['proc_track']['x'][fidx], 'y':track['proc_track']['y'][fidx]})
	for fidx, fname in tqdm.tqdm(enumerate(flist), total = len(flist)):
		if fidx in dictGT: # This frame has label
			for gtThisFrame in dictGT[fidx]: # What this label is ?
				faceGT = gtThisFrame[0:4]
				labelGT = gtThisFrame[4]
				idGT = gtThisFrame[5]
				ious = []
				for face in faces[fidx]: # Find the right face in my result
					faceLocation = [int(face['x']-face['s']), int(face['y']-face['s']), int(face['x']+face['s']), int(face['y']+face['s'])]
					faceLocation_new = [int(face['x']-face['s']) // 2, int(face['y']-face['s']) // 2, int(face['x']+face['s']) // 2, int(face['y']+face['s']) // 2]
					iou = bb_intersection_over_union(faceLocation_new, faceGT, evalCol = True)
					if iou > 0.5:
						ious.append([iou, round(face['score'],2)])
				if len(ious) > 0: # Find my result
					ious.sort()
					labelPredict = ious[-1][1]
				else:					
					labelPredict = 0
				x1 = faceGT[0]
				y1 = faceGT[1]
				width = faceGT[2] - faceGT[0]
				predictionSet[idGT][0].append(labelPredict)
				predictionSet[idGT][1].append(labelGT)
	names = ['long', 'bell', 'boll', 'lieb', 'sick', 'abbas'] # Evaluate
	names.sort()
	F1s = 0
	for i in names:
		scores = numpy.array(predictionSet[i][0])
		labels = numpy.array(predictionSet[i][1])
		scores = numpy.int64(scores > 0)
		F1 = f1_score(labels, scores)
		ACC = accuracy_score(labels, scores)
		if i != 'abbas':
			F1s += F1
			print("%s, ACC:%.2f, F1:%.2f"%(i, 100 * ACC, 100 * F1))
	print("Average F1:%.2f"%(100 * (F1s / 5)))	  

# Main function
def main():
	# This preprocesstion is modified based on this [repository](https://github.com/joonson/syncnet_python).
	# ```
	# .
	# ├── pyavi
	# │   ├── audio.wav (Audio from input video)
	# │   ├── video.avi (Copy of the input video)
	# │   ├── video_only.avi (Output video without audio)
	# │   └── video_out.avi  (Output video with audio)
	# ├── pycrop (The detected face videos and audios)
	# │   ├── 000000.avi
	# │   ├── 000000.wav
	# │   ├── 000001.avi
	# │   ├── 000001.wav
	# │   └── ...
	# ├── pyframes (All the video frames in this video)
	# │   ├── 000001.jpg
	# │   ├── 000002.jpg
	# │   └── ...	
	# └── pywork
	#     ├── faces.pckl (face detection result)
	#     ├── scene.pckl (scene detection result)
	#     ├── scores.pckl (ASD result)
	#     └── tracks.pckl (face tracking result)
	# ```

	prepare_runtime_dirs(args, clean = (args.skipClean == False))
	if args.stage:
		if args.stage not in VALID_STAGES:
			raise ValueError(f'Unsupported stage: {args.stage}')
		run_stage(args, args.stage)
		return

	extract_video_stage(args)
	extract_audio_stage(args)
	extract_frames_stage(args)
	scene = detect_scenes_stage(args)
	faces = detect_faces_stage(args)
	allTracks = track_faces_stage(args, scene = scene, faces = faces)
	vidTracks = crop_tracks_stage(args, allTracks = allTracks)
	scores = score_asd_stage(args, vidTracks = vidTracks)

	if args.evalCol == True:
		evaluate_col_ASD(vidTracks, scores, args) # The columnbia video is too big for visualization. You can still add the `visualization` funcition here if you want
		quit()
	else:
		# Visualization, save the result as the new video	
		render_overlay_stage(args, vidTracks = vidTracks, scores = scores)	

if __name__ == '__main__':
    main()
