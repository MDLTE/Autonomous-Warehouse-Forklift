"""Renderiza la textura real de los ArUco del mundo a distancias/angulos conocidos
y verifica distancia y bearing que mide aruco_detector_sim (sin ROS).

    python3 tools/headless_sim/test_aruco_detector.py
"""
import sys, os, math, numpy as np, cv2
import fake_ros as fr
HERE=os.path.dirname(os.path.abspath(__file__))
SRC=os.path.abspath(os.path.join(HERE,'..','..','src')); fr.install(SRC)
sys.path[:0]=[os.path.join(SRC,'puzzlebot_ros')]
fr.SIM.params={'aruco_detector_sim':{'show_view':False}}
from puzzlebot_ros.aruco_detector_sim import ArucoDetectorSim
det=ArucoDetectorSim()
W,H=1280,720; f=(W/2)/math.tan(1.047/2)
K=np.array([[f,0,W/2+0.5],[0,f,H/2+0.5],[0,0,1]]); det.K=K; det.have_info=True
S=0.15
print(f'fx={f:.1f}')
print(' real: dist   lat  giro |  medido: dist  bearing   error')
worst=0; mids=[3,0,7,10]
for n,(Z,Xl,rot) in enumerate([(0.6,0,0),(1.0,0.2,0),(1.5,-0.4,20),(2.0,0.5,-30),(3.0,0.6,0),(3.5,-0.8,40)]):
    mid=mids[n%4]
    tex=cv2.imread(os.path.join(SRC,f'slam_pkg/aruco_models/aruco_{mid}/materials/textures/aruco_{mid}.png'),0)
    th=math.radians(rot); h=S/2
    loc=np.array([[-h,-h],[h,-h],[h,h],[-h,h]])
    P=np.array([[Xl+a*math.cos(th), -0.09+b, Z+a*math.sin(th)] for a,b in loc])
    uv=(K@P.T).T; uv=uv[:,:2]/uv[:,2:]
    src=np.float32([[0,0],[tex.shape[1],0],[tex.shape[1],tex.shape[0]],[0,tex.shape[0]]])
    Hm=cv2.getPerspectiveTransform(src,np.float32(uv))
    img=np.full((H,W),200,np.uint8)
    warp=cv2.warpPerspective(tex,Hm,(W,H),flags=cv2.INTER_LINEAR)
    mask=cv2.warpPerspective(np.full_like(tex,255),Hm,(W,H))>0
    img[mask]=warp[mask]
    corners,ids,_=det.detector.detectMarkers(img)
    if ids is None: print(f' {Z:4.1f} {Xl:5.2f} {rot:4d} |  NO DETECTADO'); continue
    ids=ids.flatten()
    d=det._solve_one(corners[0],int(ids[0]))
    # rango horizontal real (camara -> centro del marcador) y bearing ROS (izquierda +)
    true_r=math.hypot(Xl,Z); true_b=-math.degrees(math.atan2(Xl,Z))
    meas_b=-d['yaw_deg']
    err=abs(d['distance_m']-true_r); worst=max(worst,err/true_r)
    print(f' {Z:4.1f} {Xl:5.2f} {rot:4d} |  id{ids[0]:<2} {d["distance_m"]:.3f}  {meas_b:6.2f}°  {err*100:4.1f} cm ({err/true_r*100:.1f}%)   real {true_r:.3f} / {true_b:6.2f}°  ok_id={ids[0]==mid}')
print(f'peor error relativo de distancia: {worst*100:.1f}%')
