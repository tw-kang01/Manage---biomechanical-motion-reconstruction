# Archived Visualization Scripts

이 파일들은 버전 관리 체계로 이전하면서 아카이브되었습니다.

## 아카이브된 파일

- **visualize_motion.py** → v3_mesh로 통합
  - 3D mesh rendering with MeshViewer
  - OpenGL/EGL 필요

- **visualize_simple.py** → v2_skeleton로 통합
  - 2D/3D plots with matplotlib
  - OpenGL 불필요

- **visualize_final.py** → v2_skeleton로 통합
  - 실제 데이터 + 3D skeleton
  - SMPL body model 사용

- **create_visualization.py** → v1_basic로 통합
  - 기본 2D plots
  - 합성 데이터 지원

- **visualize_safe.py** → v1_basic로 통합
  - 안전한 visualization
  - 항상 작동 보장

## 새 버전 체계

### v1_basic (visualize_v1_basic.py)
- 2D swivel angle plots
- Windows/Linux 공통
- OpenGL 불필요
- 항상 작동

### v2_skeleton (visualize_v2_skeleton.py)
- 3D skeleton visualization
- matplotlib 3D plots
- OpenGL 불필요
- Windows/Linux 공통

### v3_mesh (visualize_v3_mesh.py)
- 3D mesh rendering
- **Pyrender for Windows**
- CheckerBoard ground
- MP4/GIF 출력

## 마이그레이션 가이드

기존 코드를 새 버전으로 변경:

```python
# 기존
python Manikin/visualize_safe.py

# 새 버전
python Manikin/visualize_v1_basic.py
```

## 주요 개선 사항

1. **버전별 명확한 구분** - 기능에 따라 v1/v2/v3 선택
2. **Windows EGL 문제 해결** - Pyrender 사용
3. **body_output 타입 처리** - 공통 유틸리티
4. **문서화** - VISUALIZATION_GUIDE.md

날짜: 2025-12-05





