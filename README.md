# 얼피 시뮬레이터 (Alpy Simulator — Physics Forge Studio)

순수 Rust 네이티브(`wgpu 30.0`, `eframe`/`egui 0.38`, `egui_dock 0.23`, WGSL) 기반 3D 물리 시뮬레이션 및 캐릭터 저작 통합 개발 환경(IDE)입니다.  
Unity 런타임, Three.js, HTML 의존성 없이 동작하며 워크스페이스 6개 크레이트 전체에 `#![forbid(unsafe_code)]`를 적용했습니다.

---

## 핵심 기능

### 1. 통합 실시간 물리 시뮬레이션 엔진 (10종 솔버, 공통 720,000 ticks/s 정수 클록)
- **240 Hz 5부위 연조직 솔버 (`soft_tissue.rs`)**: 가슴·둔부·복부·허벅지·팔뚝 20노드 초탄성 스프링-질량 결합, 5종 프리셋(`Off` / `Realistic` / `Soft` / `Extreme` / `JellyOverdrive`), 실시간 5부위 파형 텔레메트리 및 0–32 mm 교정 GPU FEM 히트맵.
- **240 Hz 3D 체적 사면체 Neo-Hookean XPBD FEM (`tet_fem.rs`)**: 5구역 3계층(피부·지방·근육 코어) `1,600`사면체/`625`정점 체적 연속체 솔버, 라이브 캐릭터 스킨·충돌기·GPU FEM 히트맵 결합, 자세 기반 능동 근육 강성 변조, 3G 충격파 및 지속 `-10G` 후면 압착(`20 FPS 2x JellyOverdrive`)에서 사면체 반전 `0건`·`det(F) >= 0.35`·부피 오차 `< 2.0%`·최대 변위 `<= 45.0 mm`.
- **270프레임 평발 생체역학 IK (`ik_motion.rs`)**: 뒤꿈치·중족골·발가락 끝 3구역 독립 보정, 내장 모션 7종, 무게중심(CoM) 및 발 지지 다각형 오버레이.
- **120 Hz 멀티 스트랜드 헤어 (`hair_sim.rs`)**: 4종 프리셋, 바람·돌풍 임펄스, 부모 기준 관절당 `34.0 deg` 제한 및 신체 캡슐 비관통 회피.
- **120 Hz VRM 1.0 SpringBone (`vrm_spring.rs`)**: 공식 `VRMC_springBone` 관절 체인 및 다중 구/캡슐 충돌체 비관통 솔버.
- **120 Hz 실크 드레이프·샹티이 레이스·허벅지 가터 XPBD (`silk_cloth.rs` + `skin_collider.rs`)**: 360도 실측 허리 윤곽 밀착, 실시간 변형 피부 삼각형 공간 격자(`BodySkinMeshCollider`) 비관통 투영, 가터 살눌림 홈 셰이더, 인터랙티브 핀 당기기 및 Undo/Redo 영속 동기화.
- **180 Hz 나일론 스타킹·올풀림·피부 압입 (`nylon_snag.rs`)**: 양다리 방사 레이캐스트 컨포멀 밀착 메시, 256x256 RGBA8 절차적 올풀림·구멍·가로 사다리 마스크, 부피 보존 멕시칸 햇 피부 압입(정점 뼈 가중치 기반 다리 완전 격리).
- **외부 모션 리타게팅 및 무기 파지 IK (`retarget.rs`)**: `.bvh` 자동 단위 정규화, Unity `.anim`(오일러/SLERP 쿼터니언/위치/스케일), 양손 무기 파지 IK 및 10손가락 전수 비관통 제어.
- **VTuber 표정·립싱크·눈깜빡임·시선 (`vtuber.rs`)**: 표정 9종, 모음 5종, 윙크 시 자동 깜빡임 억제, VRM 1.0 및 비-VRM 폴백 모프 지원.
- **2 m부터 2 um까지 Lifted-Origin 광학 현미경 (`optics.rs`, `optics.wgsl`)**: 5종 절차적 미세광학 표본(`Skin`, `Cloth`, `Carpet`, `Hair`, `Iris`), 7단계 줌(`2000 mm`부터 `0.002 mm`까지), 컴파일러 fast-math 접힘을 차단하는 런타임 배리어 및 하드웨어 FMA 이중단정밀도 연산, 4종 A/B 비교 분할.

### 2. 5구역 네이티브 도킹 IDE 및 셰이딩
- 좌측 씬 아웃라이너(기본 4인 프리셋 · 로컬 아바타 자동 탐색 · 최근 목록 · 455본 검색/선택) & **3D 카탈로그 브라우저**(기본 빈 카탈로그 `catalog_sources.json`, 사용자 로컬 폴더 및 `unified_catalog.json` 연결은 `.gitignore` 대상 `catalog_sources.local.json`에 분리 저장, `.glb`/`.vrm`/`.fbx`/`.obj` 즉시 로드 및 `.blend` 백그라운드 Blender 자동 변환·캐시) | 중앙 3D 뷰포트(6종 셰이딩: PBR, Endfield Cel-NPR, Silver Palace Hybrid, FEM 히트맵, Studio Clay, 밀도 적응형 와이어프레임 + 파일 드래그 앤 드롭) + 타임라인·파형·AI 작업 로그 | 우측 7개 인스펙터 탭.
- **조작 프리셋**: Unity 스타일(`RMB` 프리룩 + `WASD`/`QE` 비행, `Alt+LMB` 오빗, `MMB` 팬, 휠 줌) 및 Blender 스타일 전환 지원.
- **물리 키 단축키 (한/영 IME 독립, `WASD`/`QE` 비충돌)**: `Ctrl+Z` 실행취소, `Ctrl+Shift+Z`/`Ctrl+Y` 다시실행, `Space` 재생/일시정지, `F` 포커스, 숫자키 `1`–`6` 인터랙티브 물리 도구 전환(`1` 선택, `2` 찌르기, `3` 피부압입, `4` 의상핀, `5` 헤어바람, `6` 본포즈).

### 3. Blender 5.3 Cycles 브리지 및 양방향 AI-Native MCP
- **Blender 5.3 Cycles 브리지 (`cycles_bridge.rs`)**: 오른손 Y-up → Z-up 변환, 비유한값 사전 차단, 정적 Python 드라이버 + JSON 파라미터 분리, 샌드박스 경로 검증, RAII 임시 디렉터리 자동 정리, 취소 가능한 GUI 백그라운드 렌더.
- **MCP 2024-11-05 (`forge-mcp`)**:
  - 내장 서버(Stdio `--mcp-stdio`, 인증·Origin 검증 루프백 HTTP `--mcp-bridge`): 씬 조회, 명령 실행, Undo/Redo, 시뮬레이션 스텝, 뷰포트 캡처, 세션 저장/불러오기 등 10종 도구.
  - 외부 MCP 클라이언트 호스트(`ExternalMcpHost`): 신뢰 목록 로컬 격리(`trusted_mcp_hosts.json`), 취소 가능한 도구 호출, 내장 모의 서버(`--mock-tripo-mcp`) GLB 왕복 지원.

---

## 워크스페이스 구조

| 크레이트 | 역할 |
|---|---|
| `crates/forge-core` | 문서 스키마 v2(`ForgeDocument`), 전역 범위(`ForgeRanges`), 통합 Undo/Redo `CommandStack`, 신뢰 MCP 레지스트리 |
| `crates/forge-assets` | FBX(`ufbx`), 하드닝된 glTF 2.0 / VRM 1.0 로더, `.bvh`/`.anim` 파서, 무기 프롭 로더, 절차적 기본 마네킹 |
| `crates/forge-physics` | 통합 시뮬레이션 파이프라인, 10종 물리 솔버(3D 사면체 Neo-Hookean FEM 포함), 실시간 변형 피부 삼각형 공간 충돌기(`BodySkinMeshCollider`), 60f 연속 프레임 지터 검증 |
| `crates/forge-render` | `wgpu` 4x MSAA 오프스크린 렌더러, `OrbitCamera`, WGSL 캐릭터·광학 셰이더, GPU 하드웨어 광학 정밀도 및 16f 연속 플리커 시험 |
| `crates/forge-mcp` | MCP 2024-11-05 JSON-RPC 2.0 파서, Stdio/HTTP 브리지 서버, 외부 MCP 호스트 |
| `crates/forge-studio` | 5구역 도킹 GUI, 기즈모·오버레이, 샌드박스 상태 관리, Blender 5.3 Cycles 브리지, CLI 진입점 |

---

## 빌드 및 실행

### 요구 사항
- Rust 1.95 이상 (Edition 2024, Rust 1.99.1 검증 완료)
- Vulkan / DirectX 12 / Metal 지원 GPU
- (선택) 오프라인 패스트레이싱 브리지용 Blender 5.x

### 기본 실행
```bash
# 네이티브 5구역 GUI IDE 실행
cargo run --release

# GUI + 루프백 HTTP MCP 브리지 (기본 127.0.0.1:17420)
cargo run --release -- --mcp-bridge --bridge-port 17420

# 헤드리스 Stdio MCP 2024-11-05 서버
cargo run --release -- --mcp-stdio

# Blender 5.x Cycles 오프라인 패스트레이싱 렌더
cargo run --release -- --render-cycles Captures/cycles_render.png

# 내장 로컬 모의 외부 MCP 서버 (테스트용 GLB 생성)
cargo run --release -- --mock-tripo-mcp

# 자동 회귀 및 하드웨어 GPU 정밀도 단위 테스트
cargo test --workspace --release --locked
```

---

## 커스텀 에셋 및 로컬 카탈로그 연결 안내

저작권 및 라이선스 준수를 위해 서드파티 바이너리 캐릭터·모션·무기 에셋(`Assets/`) 및 개인 카탈로그 경로(`catalog_sources.local.json`)는 본 MIT 공개 저장소에 포함하지 않습니다.  
저장소는 빈 카탈로그(`catalog_sources.json`: `sources: []`)로 배포되며, `Assets/` 폴더가 없어도 내장 절차적 폴백 마네킹으로 즉시 실행됩니다.

- **파일 열기 / 드래그 앤 드롭**: 상단 바 `파일 열기`, 좌측 아웃라이너 `+ 캐릭터 파일 불러오기`, 또는 앱 창에 `.fbx` / `.vrm` / `.glb` / `.gltf` / `.obj` / `.blend`(자동 변환) · 모션(`.bvh` / `.anim`) 파일을 직접 끌어다 놓아 즉시 불러올 수 있습니다.
- **3D 카탈로그 탭**: 좌측 `3D 카탈로그` 탭에서 `+ 폴더 연결` 버튼으로 본인 PC의 로컬 3D 폴더(또는 `unified_catalog.json` 포함 카탈로그 루트)를 연결하면 `catalog_sources.local.json`(Git 미추적)에 저장되어 모델 검색·필터·1클릭 불러오기를 사용할 수 있습니다.
- **로컬 `Assets/` 구조**:

```text
Assets/
├── Alet/       # 기본 FBX 캐릭터 및 텍스처
├── Avatars/    # VRM 1.0 / glTF 2.0 (.vrm, .glb) 아바타 및 로컬 프리셋
├── Clips/      # 외부 모션 클립 (.bvh, Unity .anim)
└── Weapons/    # 무기 프롭 (.fbx) 및 Base/Normal/Mask PBR 텍스처
```

---

## 상세 문서

- [기능 명세서 (docs/FUNCTIONAL_SPEC.md)](docs/FUNCTIONAL_SPEC.md)
- [설계 원칙 (docs/design-principles.md)](docs/design-principles.md)
- [프로젝트 목표 (docs/project-goals.md)](docs/project-goals.md)
- [Phase 5 극한 물리 로드맵 및 TODO (docs/ROADMAP_TODO.md)](docs/ROADMAP_TODO.md)
- [실증 조사: wgpu Compute XPBD GPU 백엔드 (docs/research/2026-12-29-wgpu-compute-xpbd.md)](docs/research/2026-12-29-wgpu-compute-xpbd.md)
- [실증 조사: 131k 삼각형 GPU 공간 해시 충돌기 (docs/research/2026-12-29-gpu-spatial-hash-131k.md)](docs/research/2026-12-29-gpu-spatial-hash-131k.md)
- [실증 조사: 3D 사면체 Neo-Hookean FEM (docs/research/2026-12-29-tet-neo-hookean-fem.md)](docs/research/2026-12-29-tet-neo-hookean-fem.md)

---

## 라이선스

본 프로젝트의 소스 코드 및 문서는 [MIT License](LICENSE)로 배포됩니다.
