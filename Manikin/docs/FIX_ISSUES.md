# MANIKIN Visualization 문제 해결 가이드

## 발생한 문제들

### 1. EGL Library 오류 (Windows 전용 문제)

```
ImportError: ('Unable to load EGL library', 'Could not find module 'EGL'...)
```

**원인**: 
- EGL은 Linux 전용 OpenGL library
- AvatarPoser는 Linux 환경에서 개발됨
- Windows는 EGL 미지원

**해결 방법** (Windows):

#### ✅ Solution 1: Pyrender 사용 (권장)
```bash
pip install pyrender

# v3_mesh가 자동으로 Pyrender 사용
python Manikin/visualize_v3_mesh.py
```

#### ✅ Solution 2: matplotlib 3D 사용
```bash
# v2_skeleton 사용 (OpenGL 완전 불필요)
python Manikin/visualize_v2_skeleton.py
```

### 2. Python 버전 문제

**권장**: Python 3.10

**Python 3.10 설치 방법**:

#### Option A: Conda
```bash
conda create -n manikin python=3.10
conda activate manikin
```

### 3. body_output 객체 타입 문제

**오류**:
```
AttributeError: 'dict' object has no attribute 'shape'
```

**원인**: `body_model()` 반환 타입이 버전에 따라 다름

**해결**: `body_output_utils.py`에서 자동 처리됨

## 새 버전 체계 (v1/v2/v3)

### ✅ v1_basic: 기본 2D Plots (추천)
- OpenGL 불필요
- Python 3.8+ 작동
- 항상 visualization 생성

### ✅ v2_skeleton: 3D Skeleton (중간)
- matplotlib 3D만 사용
- OpenGL 불필요
- Windows/Linux 공통

### ✅ v3_mesh: 3D Mesh (고급)
- **Pyrender (Windows 지원!)**
- Full body mesh
- MP4/GIF 출력

## 빠른 해결책

### 지금 당장 visualization이 필요하다면:

```bash
# 1. v1 버전 실행 (OpenGL 불필요)
python Manikin/visualize_v1_basic.py

# 2. 출력 확인
ls Manikin/outputs/v1_basic/*.png
```





