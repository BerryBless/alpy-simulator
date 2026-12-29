# 얼피 시뮬레이터 (Alpy Simulator — Physics Forge Studio) Phase 5 극한 물리 로드맵 및 TODO

- **문서 버전**: 1.0 (v1.0 기반 확정 및 Phase 5 확장 설계, 2026-12-29)
- **관련 문서**: [기능 명세서 (FUNCTIONAL_SPEC.md)](./FUNCTIONAL_SPEC.md)
- **원칙**:
  - 순수 Rust 네이티브(`wgpu`, `eframe`/`egui`, WGSL), `#![forbid(unsafe_code)]`, Unity/Three.js/HTML 의존성 없음.
  - 모든 신규 물리 솔버는 결정론적 고정 주파수 정수 클록(`PHYS_TICKS_PER_SEC = 720_000`) 및 독립 수치 반례·GPU 하드웨어 회귀 시험을 통과해야 병합한다.

---

## 현재 v1.0 기반 완료 현황

- 9종 실시간 시뮬레이션 엔진 통합 완료: 240 Hz 5부위 연조직, 270프레임 평발 생체역학 IK, 120 Hz 헤어 체인, 120 Hz VRM 1.0 SpringBone, 120 Hz 실크·레이스·가터 XPBD + 실시간 변형 피부 삼각형 공간 충돌기(`BodySkinMeshCollider`), 180 Hz 나일론 스타킹·올풀림·피부 압입(정점 뼈 가중치 기반 다리 완전 격리), `.bvh`/`.anim` 리타게팅·10손가락 비관통 무기 파지, VTuber 표정·립싱크, 2 m부터 2 um까지 Lifted-Origin 광학 현미경(실제 Vulkan GPU 하드웨어 이중단정밀도 배리어 검증).
- Blender 5.3 Cycles 오프라인 패스트레이싱 브리지 + 양방향 AI-Native MCP 2024-11-05(Stdio / 루프백 HTTP / 외부 MCP 호스트) + 5구역 네이티브 도킹 IDE.

---

## Phase 5 — 극한(VFX·연구급) 물리 확장 TODO

### P5-1. 3D 체적 사면체 Neo-Hookean FEM 연조직 및 자가 접촉 (Self-Contact)

현재 `SoftTissue240HzSolver`(20노드 집중 스프링-질량)를 진짜 3D 체적 연속체 물리 계층으로 승격한다.

- [ ] **오프라인·초기화 사면체 메시 생성기 (`crates/forge-physics/src/tet_fem.rs`)**
  - 가슴·둔부·복부·허벅지 스킨 서브메시 내부에 3D 사면체(Tetrahedral) 볼륨 메시(피부 외피 / 지방층 / 근육 코어 3계층) 생성 및 바리센트릭 임베딩(Barycentric Skin Embedding) 구축.
- [ ] **XPBD Neo-Hookean 체적 솔버 (240 Hz)**
  - 변형 구배 행렬 $F = D_s D_m^{-1}$ 기반 정수압(부피 보존 $\det(F) = 1$, Poisson's ratio `0.48–0.495`) + 편차 탄성 제약 구현.
  - 근골격 자세 변화에 따른 **능동 근육 수축 강성 변조(Active Muscle Stiffening)** 및 피부-근막 미끄러짐(Fascia Sliding) 제약 추가.
- [ ] **연조직-신체 자가 접촉(Self-Contact Deformation)**
  - 팔-가슴 압박, 양쪽 가슴 중앙 접촉, 양 허벅지 내측 밀착 시 사면체 간 반발·납작 변형을 실시간으로 계산.
- [ ] **검증 게이트**
  - 극한 가속도(`20 FPS`, `2.0x` 배속, `3.0x` 충격파)에서 사면체 반전(`det(F) <= 0`) 0건, 부피 오차 `< 2.0%`, NaN 0건.

---

### P5-2. 양방향 의상-피부 연성 (Two-Way Cloth-Flesh Coupling) 및 응력 기반 동적 올풀림

현재 단방향(피부 삼각형 → 의상 투영, 가터 홈 셰이더 변위) 구조를 진정한 양방향 힘 교환 구조로 고도화한다.

- [ ] **양방향 의상-피부 압력 교환 (`silk_cloth.rs` + `tet_fem.rs`)**
  - 가터 밴드·허리밴드·타이트 의상의 XPBD 라그랑주 승수 $\lambda$를 실제 접촉 법선력 $f_n = \lambda / \Delta t^2$으로 환산해 체적 FEM 피부 노드에 직접 인가하고, 피부 반력이 다시 의상 장력으로 되돌아오는 양방향 연성 구현.
- [ ] **의상 자가 충돌(Cloth Self-Collision) 및 연속 시간 충돌(CCD)**
  - 공간 해시 + 삼각형-점(VF) / 엣지-엣지(EE) 근접 거리 제약을 도입해 실크 주름 겹침 및 다층 의상(스타킹 + 실크 스커트 + 레이스) 관통을 차단.
- [ ] **응력 기반 동적 파단 및 올풀림 전파 (`nylon_snag.rs`)**
  - 스타킹 각 엣지의 실시간 인장 응력이 데니어별 임계치($\sigma_{\text{yield}}(\text{denier})$)를 초과하면 자동으로 코(loop)가 터지며 주응력 방향을 따라 세로 올풀림(ladder run)이 실시간 전파되는 동적 파단 모델 구현.
- [ ] **검증 게이트**
  - 다층 의상 + 전신 모션 270프레임에서 피부-의상 삼각형 교차 0건, 의상 자가 관통 0건, 인장 한계 초과 시 재현 가능한 결정론적 올풀림 전파 확인.

---

### P5-3. `wgpu` Compute Shader GPU 병렬 물리 백엔드 (`crates/forge-physics-gpu`)

CPU 싱글 스레드 병목을 제거하고 실시간 60 FPS 이상에서 초고해상도 물리를 구동한다.

- [ ] **WGSL Compute 파이프라인 및 스토리지 버퍼 레이아웃 설계**
  - 그래프 컬러링(Graph Coloring) 기반 병렬 XPBD 패스(신장·전단·굽힘·체적 제약) 및 GPU 공간 해시 그리드(Radix Sort / Atomic Bucket) 구현.
  - 물리 결과를 CPU 왕복 없이 `ForgeRenderer` 정점 스토리지 버퍼로 직접 전달(Zero-Copy GPU Skinning & Cloth Stream).
- [ ] **초고해상도 타깃 스케일**
  - 실크 의상 `8,000–16,000` 정점 (120 Hz)
  - 사면체 연조직 FEM `30,000–50,000` 사면체 (240 Hz)
  - 가닥 단위 헤어(`Cosserat Rod` XPBD) `4,000+` 가닥 + 3D Curl-Noise 와류 바람 + 가닥 간 마찰·뭉침(120 Hz)
- [ ] **검증 게이트**
  - RTX 4080 기준 GPU 물리 프레임 시간 `< 4.0 ms`, CPU 레퍼런스 솔버 대비 결정론 오차 및 NaN 0건, `wgpu` 컴퓨트 자동 단위 시험 포함.

---

### P5-4. 강체-연체 반동 연성(Recoil Coupling) 및 SPH 땀·물방울·습윤 의상 물리

- [ ] **강체-연체 충격파 연성 (`retarget.rs` + `soft_tissue.rs` + `hair_sim.rs` + `silk_cloth.rs`)**
  - 총기 발사(`Fire_Pistol.anim`, `MP7`, `Shotgun`) 시 물리 반동 임펄스를 손목 → 팔꿈치 → 어깨 → 가슴/복부 연조직 및 헤어·실크 의상으로 전파.
  - 탄피(`Shell.fbx`)·탄창 강체 배출 및 바닥 바운스/마찰 시뮬레이션 추가.
- [ ] **SPH/PBF 땀·물방울 유체 및 습윤 의상(Wet Fabric) 물리**
  - 피부 표면 곡률·중력을 따라 흐르는 땀/물방울 입자 시뮬레이션(표면장력 + 피부 부착력).
  - 젖음도 필드(`wetness ∈ [0, 1]`)에 따라 실크·나일론의 단위 질량 증가, 피부 밀착 마찰 계수 급상승, Beer-Lambert 광학 투과율 및 거칠기(Roughness) 실시간 변조.
- [ ] **검증 게이트**
  - 반동 발사 60프레임에서 연조직 파형 에너지 보존·안정 감쇠 확인, 습윤 상태 의상 신장 `< 12%` 및 관통 0건.

---

### P5-5. 알려진 v1.0 비차단 폴리싱 및 생태계 확장 백로그

- [ ] **외부 MCP 클라이언트 I/O 스레드 명시적 `join()` 회수 (`crates/forge-mcp/src/ext_client.rs`)**
  - Phase 4 감사 Low 2건 반영: 취소·종료 시 내부 stdin/stdout 보조 스레드를 명시적으로 `join()`하여 자원 회수 완결성 확보.
- [ ] **Cycles 브리지 컷아웃 정점 알파(`COLOR_0.a`) 전달 (`crates/forge-studio/src/cycles_bridge.rs`)**
  - Phase 4 감사 Low 1건 반영: OBJ/MTL 외에 정점 컬러 알파 채널을 Blender Python 드라이버로 전달해 glTF 2.0 `MASK` 정점 알파까지 100% 일치.
- [ ] **상용 외부 3D 생성 MCP 실전 어댑터 및 프리셋**
  - Tripo3D / Meshy / Rodin Stdio·Streamable HTTP MCP 프로덕션 프로필 템플릿 및 원클릭 자동 리깅-피직스 바인딩 워크플로.
- [ ] **대화형 GUI 성능·입력 자동 E2E 테스트**
  - 실제 윈도우 이벤트 루프 기반 마우스 오빗·기즈모 드래그·실시간 60 FPS 프레임 타임 프로파일링 스위트 구축.
