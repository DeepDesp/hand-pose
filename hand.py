import time
import argparse
from pathlib import Path
from collections import deque, Counter
import cv2
import numpy as np
import mediapipe as mp

ROOT = Path(__file__).resolve().parent
FINGERS = [[0,1,2,3,4],[0,5,6,7,8],[5,9,10,11,12],[9,13,14,15,16],[13,17,18,19,20],[17,0]]
COLORS = [(95,180,253),(106,226,157),(231,213,82),(255,151,122),(216,139,241),(174,180,187)]

def gesture(p):
    norm = np.linalg.norm
    palm = norm(p[9]-p[0])
    if palm < 1e-6:
        return "Other"
    def extended(t):
        a,b = p[t-2]-p[t-3],p[t]-p[t-2]
        return a@b > .48*norm(a)*norm(b) and norm(p[t]-p[0])>1.16*norm(p[t-2]-p[0])
    i,m,r,l = [extended(t) for t in (8,12,16,20)]
    if m and r and l and norm(p[4]-p[8]) < .46*palm and not i:
        return "OK"
    if i and m and r and l:
        return "Paper"
    if i and m and not r and not l:
        return "Scissors"
    if not any([i,m,r,l]) and all(norm(p[t]-p[0])<1.38*palm for t in (8,12,16,20)):
        return "Rock"
    return "Other"

def detector(video=False):
    v=mp.tasks.vision
    opts=v.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=(ROOT/'hand_landmarker.task').read_bytes()),
        running_mode=v.RunningMode.VIDEO if video else v.RunningMode.IMAGE,
        num_hands=1,min_hand_detection_confidence=.4,min_hand_presence_confidence=.4)
    return v.HandLandmarker.create_from_options(opts)

def infer(model,frame,ms=None):
    img=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    res=model.detect(img) if ms is None else model.detect_for_video(img,ms)
    if not res.hand_landmarks:
        return None,None
    def xyz(row):
        return np.array([[t.x,t.y,t.z] for t in row])
    return xyz(res.hand_landmarks[0]),xyz(res.hand_world_landmarks[0])

def bones(im,xy):
    for ids,c in zip(FINGERS,COLORS):
        cv2.polylines(im,[xy[ids]],False,c,3,cv2.LINE_AA)
    for i,pt in enumerate(xy):
        cv2.circle(im,pt,6 if i in (4,8,12,16,20) else 4,(245,249,250),-1,cv2.LINE_AA)

def label(im,msg,x,y,scale=.6,color=(230,240,244)):
    cv2.putText(im,msg,(x,y),cv2.FONT_HERSHEY_DUPLEX,scale,color,1,cv2.LINE_AA)

def view(frame,uv,p,name,yaw,fps):
    im=np.full((640,1200,3),(37,27,18),np.uint8)
    h,w=frame.shape[:2]
    k=min(720/w,480/h)
    a,b=round(w*k),round(h*k)
    x,y=24+(720-a)//2,92+(480-b)//2
    im[y:y+b,x:x+a]=cv2.resize(frame,(a,b))
    label(im,'HAND POSE    /    MONOCULAR RGB',24,48,.74)
    label(im,'3D   /   21 JOINTS',790,48,.71,(146,229,175))
    label(im,f'{fps:.1f} FPS',625,48)
    if p is not None:
        bones(im[y:y+b,x:x+a],np.rint(uv[:,:2]*[a,b]).astype(np.int32))
        c,s=np.cos(yaw),np.sin(yaw)
        R=np.array([[c,0,s],[.32*s,.947,-.32*c],[-.947*s,.32,.947*c]])
        v=(p-p.mean(axis=0))@R.T
        scale=173/max(.08,np.abs(v[:,:2]).max())
        bones(im,np.rint(v[:,:2]*scale+[976,300]).astype(np.int32))
        for ax,t,col in zip(R.T,'XYZ',COLORS):
            to=tuple(np.int32([815,475]+ax[:2]*38))
            cv2.arrowedLine(im,(815,475),to,col,2)
            label(im,t,*to,.42,col)
    label(im,name,810,555,1.08,(138,232,182))
    label(im,'A / D   rotate      R   auto orbit      Q / Esc   quit',24,615,.57)
    return im

def run(src,gpu=False,bone_mm=None):
    if gpu:
        from precision import Pose,calibrate
        estimator=Pose()
    cam=src.isdigit()
    cap=cv2.VideoCapture(int(src) if cam else src)
    if not cap.isOpened():
        raise RuntimeError("无法打开视频源，请检查摄像头权限、占用或设备编号")
    names=deque(maxlen=5)
    last=-1
    yaw=.58
    auto=True
    start=prev=time.monotonic()
    fps=0
    try:
        with detector(True) as model:
            while True:
                ok,frame=cap.read()
                if not ok:
                    if cam: raise RuntimeError("无法读取摄像头")
                    break
                if cam: frame=cv2.flip(frame,1)
                now=time.monotonic()
                dt=max(.001,now-prev)
                last=max(last+1,int((now-start)*1000))
                uv,p=infer(model,frame,last)
                if p is None:
                    names.clear()
                else:
                    names.append(gesture(p))
                    if gpu:
                        # Expect a physical right hand. Undo webcam mirroring for WiLoR.
                        xy=uv[:,:2]*[frame.shape[1],frame.shape[0]]
                        center=(xy.min(0)+xy.max(0))/2
                        k=256/max(32,1.55*np.ptp(xy,axis=0).max())
                        mat=np.column_stack((np.eye(2)*k,128-center*k))
                        crop=cv2.warpAffine(frame,mat,(256,256))
                        p=estimator.predict(cv2.flip(crop,1) if cam else crop)
                        if bone_mm is not None:
                            p=calibrate(p,bone_mm/1000)
                        if cam:p[:,0]*=-1
                name=Counter(reversed(names)).most_common(1)[0][0] if names else 'No hand'
                if auto:yaw+=.55*min(dt,.1)
                fps=.88*fps+.12/dt
                prev=now
                cv2.imshow('Hand Pose',view(frame,uv,p,name,yaw,fps))
                key=cv2.waitKey(1)&255
                if key in (27,ord('q')) or cv2.getWindowProperty('Hand Pose',cv2.WND_PROP_VISIBLE)<1:break
                if key in (97,100):
                    auto=False
                    yaw+=.18 if key==100 else -.18
                if key==114:auto=not auto
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--source',default='0')
    arg.add_argument('--gpu',action='store_true')
    arg.add_argument('--bone-mm',type=float)
    args=arg.parse_args()
    if args.bone_mm is not None and (not args.gpu or not 0<args.bone_mm<100):
        arg.error('Use --gpu and a measured middle MCP to PIP length in mm')
    run(args.source,args.gpu,args.bone_mm)
