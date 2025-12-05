# MANIKIN Visualization Guide

## 버전별 특징

| 버전 | 파일 | 플랫폼 | 3D 렌더링 | 속도 | 출력 |
|------|------|--------|-----------|------|------|
| **v1** | `visualize_v1_basic.py` | Win/Linux | ❌ | 빠름 | PNG (2D plots) |
| **v2** | `visualize_v2_skeleton.py` | Win/Linux | matplotlib | 중간 | PNG (3D skeleton) |
| **v3** | `visualize_v3_mesh.py` | Win/Linux | Pyrender | 느림 | MP4/GIF (3D mesh) |

## 버전 선택 가이드

### v1_basic - 추천 (항상 작동)
- 빠른 swivel angle 분석 필요
- OpenGL 설치 불가
- 통계만 필요

### v2_skeleton - 3D 구조 확인
- 3D skeleton 구조 확인
- Joint 움직임 trajectories 분석
- OpenGL 없이 3D 시각화

### v3_mesh - 고품질 렌더링
- Publication용 고품질 visualization
- Full body mesh 필요
- Video/GIF 출력

## Windows에서 사용법

### 1단계: Python 3.10 환경 설정

```bash
conda create -n manikin python=3.10 -y
conda activate manikin
```

### 2단계: 패키지 설치

**v1 필수 패키지:**
```bash
pip install torch numpy matplotlib
pip install human-body-prior
```

**v3 추가 패키지:**
```bash
pip install pyrender imageio trimesh opencv-python
```

### 3단계: 실행

```bash
python Manikin/visualize_v1_basic.py
python Manikin/visualize_v2_skeleton.py
python Manikin/visualize_v3_mesh.py
```

## Windows EGL 문제 해결

### 문제
```
ImportError: Unable to load EGL library
```

### 해결책
Pyrender 사용 (v3_mesh에 구현됨)

```bash
pip install pyrender
```

## 출력 파일

### v1_basic/
- `swivel_timeseries.png`
- `swivel_combined.png`
- `swivel_histogram.png`

### v2_skeleton/
- `skeleton_multiview.png`
- `joint_trajectories.png`

### v3_mesh/
- `body_mesh_3d.gif`
- `body_mesh_3d.mp4`
- `frames/frame_*.png`

## 비교표

| 특징 | v1_basic | v2_skeleton | v3_mesh |
|------|----------|-------------|---------|
| **속도** | ⚡⚡⚡ | ⚡⚡ | ⚡ |
| **품질** | ⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **설정** | 쉬움 | 쉬움 | 중간 |
| **Windows** | ✅ | ✅ | ✅ (Pyrender) |

## 추천 워크플로우

### 빠른 분석
```bash
python Manikin/visualize_v1_basic.py
```

### 구조 확인
```bash
python Manikin/visualize_v2_skeleton.py
```

### Publication용
```bash
conda activate manikin
pip install pyrender
python Manikin/visualize_v3_mesh.py
```

---

**버전:** 1.0  
**날짜:** 2025-12-05  
**플랫폼:** Windows + Linux





