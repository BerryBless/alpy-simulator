# Physics Forge Studio (Rust Native Edition) — 기능 명세서 (Functional Specification)

- **문서 버전**: 1.3 (Phase 1–5 핵심 달성: 3D 사면체 Neo-Hookean FEM, 60f 연속 프레임 지터·16f GPU 플리커·8액션 5구역 GUI E2E·Cycles 정점 알파·MCP 스레드 회수 반영, 2026-12-29)
- **프로젝트 경로**: `F:\AI\Projects\physics-forge-studio-rs`
- **관련 문서**: [Phase 5 극한 물리 로드맵 및 TODO (ROADMAP_TODO.md)](./ROADMAP_TODO.md)
- **실행 바이너리**: `target\release\physics-forge-studio.exe`
- **런타임 스택**: 순수 Rust 네이티브 (`wgpu 30.0.2` Vulkan/DX12, `eframe`/`egui 0.38.1`, `egui_dock 0.23.0`, `egui_plot 0.39.0`, WGSL 셰이더, `ufbx` FBX 로더, `gltf` VRM 1.0 / glTF 2.0 로더). Unity 런타임, Three.js, HTML 의존성 없음.
- **메모리 안전성 원칙**: 워크스페이스 6개 크레이트 전체 `#![forbid(unsafe_code)]` 선언, `crates/` 전체 Rust 소스 내 독립 `unsafe` 키워드 0건.

---

## 1. 시스템 아키텍처 및 크레이트 책임

| 크레이트 | 진입 파일 | 핵심 책임 |
|---|---|---|
| `forge-core` | `crates/forge-core/src/lib.rs` | 문서 모델(`ForgeDocument` 스키마 v2), 전역 수치 범위(`ForgeRanges`), Undo/Redo 통합 커맨드 스택(`ForgeCommand`, `CommandStack`), `TrustedMcpRegistry`, 텔레메트리 및 `ProofReport` |
| `forge-assets` | `crates/forge-assets/src/lib.rs` | 자급형 `Assets/` 경로 해석(`BuiltinAssetPaths`), FBX(`fbx_loader`), 하드닝된 glTF 2.0 / VRM 1.0 로더(`gltf_loader`), 외부 모션(`.bvh`, Unity `.anim`) 파서(`motion_loader`), 무기 프롭 로더(`load_weapon_prop`) |
| `forge-physics` | `crates/forge-physics/src/lib.rs` | 통합 물리 파이프라인(`SimulationEngine`) 및 10개 시뮬레이션 솔버(집중 연조직, 3D 사면체 Neo-Hookean FEM, 평발 IK/모션, 헤어, VRM SpringBone, 실크 XPBD, 나일론 올풀림·피부 압입, 외부 모션 리타게팅·무기 파지, VTuber 표정·립싱크, Lifted-Origin 광학 현미경) |
| `forge-render` | `crates/forge-render/src/lib.rs` | 4x MSAA 오프스크린 `wgpu` 렌더러(`ForgeRenderer`), `OrbitCamera`, 6종 캐릭터 셰이딩 WGSL(`character.wgsl`), 2 m–2 um 광학 벤치 WGSL(`optics.wgsl`), 동적 의상/무기 프롭 버퍼 업로드 |
| `forge-mcp` | `crates/forge-mcp/src/lib.rs` | MCP 2024-11-05 JSON-RPC 2.0 파서·디스패처(내장 도구 10종), Stdio 서버(`serve_stdio`), 인증 헤더 및 Origin 검증 루프백 HTTP 브리지(`LiveHttpBridge`), 취소 가능한 외부 MCP 클라이언트(`ExternalMcpHost`) |
| `forge-studio` | `crates/forge-studio/src/main.rs` | 5구역 도킹 GUI(`ui.rs`), 뷰포트 기즈모·오버레이(`gizmo.rs`), 상태 관리·샌드박스 경로 검증·헤드리스 증빙 러너(`studio_state.rs`), Blender 5.3 Cycles 브리지·4x4 컨택트 시트·모의 외부 MCP 서버(`cycles_bridge.rs`) |

---

## 2. 전역 수치 범위 및 시간 계통 (`ForgeRanges`, `crates/forge-core/src/ranges.rs`)

| 항목 | 상수 / 범위 | 비고 |
|---|---|---|
| 문서 스키마 버전 | `SCHEMA_VERSION = 2` | 중복 JSON 키(이스케이프 포함)·깊이 초과·알 수 없는 필드 엄격 거부 |
| 클립 길이 / 프레임 | `4.5 s` / `270 frames` (`60.0 FPS`) | 정수 물리 클록 `PHYS_TICKS_PER_SEC = 720_000` ticks/s 공유 |
| 단일 프레임 델타 상한 | `MAX_STEP_DT = 1/15 s` | 15 FPS x 2.0x 배속에서도 시간 손실 없이 고정 서브스텝 유지 |
| 배속 (`time_scale`) | `[0.05, 2.0]` | 외부 모션·내장 IK·물리 솔버 공통 적용 |
| 체형 슬라이더 (14채널) | `[-1.0, 1.0]` | 프리셋 5종 + 14개 독립 채널 |
| 카메라 | 반경 `[0.20, 12.0] m`, 피치 `[-80, 80] deg`, 시야각 `[15, 90] deg`, 요 `[-180, 180] deg` 정규화 | Unity / Blender 조작 프리셋 지원 |
| 노출 (`exposure`) | `[0.25, 3.0]` | Cycles 브리지에서 `log2(exposure)` EV로 변환(`[-2.0, 2.0]`) |
| 연조직 부위 파라미터 | 강도 `[0.0, 2.0]`, 강성 `[0.4, 2.0]`, 감쇠 `[0.2, 2.0]`, 최대변위 배율 `[0.0, 2.0]`, 중력 `[0.0, 2.5]`, 결합 `[0.0, 1.0]`, 충격파 상한 `3.0` | 비유한값 즉시 거부 |
| 광학 벤치 시야 (`span_mm`) | `[0.002, 2000.0] mm` (2 um부터 2 m까지) | 팬 범위 `[-500.0, 500.0] mm`, 4종 A/B 분할 모드(`0..=3`) |

---

## 3. 시뮬레이션 솔버 기능 명세 (`crates/forge-physics/src/`)

모든 고정 주파수 솔버는 부동소수점 누적 오차를 제거하기 위해 공통 정수 클록 `PHYS_TICKS_PER_SEC = 720_000` ticks/s (`240`, `180`, `120`, `60`, `30`, `20 Hz` 전부 정확 나누어떨어짐)를 사용한다.

### 3.1. 240 Hz 5부위 연조직 솔버 (`soft_tissue.rs`, `SoftTissue240HzSolver`)
- **서브스텝**: `240 Hz` (`SUBSTEP_TICKS = 3_000`, `dt = 1/240 s`, 프레임당 최대 `36` 서브스텝, 속도 상한 `20.0 m/s`).
- **바인딩 노드**: Alet 기준 총 **20개 노드**, 5개 부위(가슴 8본, 둔부 4본, 복부 2본, 허벅지 4본, 팔뚝 2본) + 이웃 노드 파동 결합 그래프.
- **프리셋 5종**: `Off`, `Realistic`, `Soft`, `Extreme`, `JellyOverdrive`.
- **안정성 보장**:
  - 지수 감쇠 기반 3축 초탄성 스프링-질량 적분 + 부모-먼저(parent-before-child) 쓰기 복원 + 6성분 유한성 검사(`nan_count`).
  - `20 FPS`, `2.0x` 배속, `JellyOverdrive`, 최대 강성(`2.0`), 최소·최대 감쇠(`0.2` 및 `2.0`), `3.0x` 충격파 조건에서 발산 0건 및 NaN 0건 보장(`soft_tissue_zero_divergence_under_20fps_2x_jelly_shockwave`).
  - 일시정지 중 클립·프레임 변경 시 불연속 플래그(`pose_discontinuity`)로 시뮬레이션 상태를 목표 위치에 깨끗하게 재동기화(`paused_clip_switch_resyncs_soft_tissue_cleanly`).
- **텔레메트리**: 5부위 실시간/피크 변위(mm), 240 Hz 서브스텝 루프 내 피크 속도(m/s), 240샘플 60 Hz 링 버퍼 파형(`WAVEFORM_LEN = 240`), GPU FEM 히트맵용 노드 위치·반경·변위 배열.

### 3.2. 평발 접지 생체역학 및 내장 모션 IK (`ik_motion.rs`, `MotionAndIKSolver`)
- **내장 클립 (7종)**: `FullShowcase`, `IdleBreath`, `Jogging`, `JumpLand`, `HipWhip`, `DeepSquat`, `ImpulseStress` (4.5 s / 270 frames).
- **맨발 평발 보정(Calibration)**: Alet 스킨 정점에서 해부학적으로 분리된 3개 영역을 독립 계측한다.
  - 뒤꿈치(발목 뒤쪽 `fwd <= 0.0`, 발 본 가중치, 발가락 본 가중치 엄격 `0.0`)
  - 중족골/발볼(발가락 관절보다 뒤쪽 `s_norm >= 0.58`, 발 본 가중치, 발가락 본 가중치 엄격 `0.0`)
  - 발가락 끝(최전방 `s_norm >= 0.85` 및 발가락 본 지배 가중치 `>= 0.50`)
- **통과 기준 (270프레임 전수 평가)**:
  - 스쿼트: 뒤꿈치·중족골 최대 높이 차 `< 1.5 mm`, 최대 발바닥 이격 `< 1.5 mm`, 최대 발끝 이격 `< 2.0 mm`, 바닥 관통 `< 0.5 mm`, 수평 미끄러짐 `< 1.0 mm`.
  - 점프: 바닥 관통 `< 0.5 mm`, 이륙/착지 접지 이격 `< 5.0 mm`, 최대 손목 프레임 스텝 `< 42.0 mm`, 최대 척추 회전 스텝 `< 10.0 deg` (C1 연속성).
- **무게중심(CoM) 및 지지 다각형**: 매 스텝 전신 CoM 투영 및 발 지지 영역 계산, 3D 뷰포트 오버레이 제공.

### 3.3. 120 Hz 헤어 체인 솔버 (`hair_sim.rs`, `HairChainSolver`)
- **서브스텝**: `120 Hz` (`HAIR_SUBSTEP_TICKS = 6_000`, `dt = 1/120 s`, 최대 `20` 서브스텝, 속도 상한 `8.0 m/s`).
- **프리셋 4종**: `Standard`, `Silky`, `Heavy`, `Bouncy` + 바람 방향/세기(명령 `[0, 10]`, GUI 슬라이더 `[0, 6]`), 돌풍 난류(명령 `[0, 2.5]`, GUI 슬라이더 `[0, 2]`), 순간 돌풍 임펄스(`PushHairWind`).
- **제약 조건**: 각도·길이 클램프 후 부모 기준 로컬 스윙(`<= 34.0 deg`, `w >= 0` 정규화) 및 `recompute_subtree` 이후 분기 시작 뼈(`ni == 0`, 예: `Hair02_Side_L_sub005`, `Hair02_Front_L_sub01`)를 포함한 전 체인 조상 관절 협력 회피(1차 6링 x 24방위 원뿔 탐색 + 사후 20단계 하향 격자 및 4링 x 32방위 원뿔 탐색, 캡슐 중심축 일치 정점 직교 법선 폴백 포함)로 7종 내장 모션 x 270프레임 최대 바람(`10.0`, 돌풍 `2.5`) 조건에서도 회전 적용 후 캡슐 관통 `<= 0.05 mm`와 관절당 회전 상한 `34.0 deg` (`MAX_JOINT_SWAY_DEG`)를 동시 유지한다.
- **Alet 실측**: 13체인, 51본, 최대 흔들림 `<= 34.0 deg`, NaN 0건.

### 3.4. 120 Hz VRM 1.0 SpringBone 솔버 (`vrm_spring.rs`, `VrmSpringBoneSolver`)
- **서브스텝**: `120 Hz` (`SPRING_SUBSTEP_TICKS = 6_000`, `dt = 1/120 s`, 최대 `20` 서브스텝).
- **규격 준수**: `VRMC_springBone` 확장 메타데이터의 관절 체인, 강성, 항력, 중력, 충돌체 그룹(Sphere / Capsule)을 직접 실행.
- **다중 충돌체 비관통 솔버**: 최대 12회 교대 투영 + 160샘플 피보나치 구면 탐색 + 상위 6개 독립 시드 접평면 12방향 반복 축소 탐색(`while cur_p > 1e-5 && step_rad > 1e-5 && iters < 80`)으로 대향 구·캡슐 및 3중 충돌체·258.75도 회전·국소 극소점 반례에서도 매 1/120 s 서브스텝 관통 `<= 1e-5 m` (0.01 mm) 보장.
- **Cinder VRM1 실측**: 14그룹, 58본, 최대 변위 `> 0.5 mm`, NaN 0건.

### 3.5. 120 Hz 실크 드레이프 & 가터 XPBD 의상 솔버 (`silk_cloth.rs`, `SilkClothSolver`)
- **서브스텝**: `120 Hz` (`CLOTH_SUBSTEP_TICKS = 6_000`, `XPBD_PASSES = 8` 반복 투영).
- **직물 3종**: `Jacquard`(실크 자카드), `Chantilly`(샹티이 레이스), `Velvet`(벨벳) + 허벅지 가터 장력(`[0, 2.5]`).
- **밀착 윤곽 및 제약 구조**: 실시간 변형 허리·허벅지 스킨에 대한 `BodySkinMeshCollider::raycast_outermost` 방사 레이캐스트(`+1.8 mm` 밀착)로 벨벳 허리밴드와 가터 링을 라이브 피부 윤곽에 밀착시키고, 신장(stretch)·전단(shear)·굽힘(bend)·단방향 테더(tether) 제약 + 6패스 교대 비신장 클램프 및 손가락·손톱을 포함한 전신 변형 피부 삼각형 공간 충돌기 기반 전 패널·허리밴드·가터 삼각형 비관통 투영(0건 교차)을 수행한다.
- **핀 상호작용 및 Undo/Redo 동기화**: 커밋 시 결정된 안정 정점 ID(`panel_index`, `vertex_index`)를 `ClothPinSpec`에 영속해 동작·점프·복합 `Batch`·Undo/Redo 중 확정된 핀 정점을 그대로 보존하며, 범위 초과 인덱스 또는 한쪽만 지정한 불완전 쌍(`(Some, None)` / `(None, Some)`)은 커밋 전 거부한다. 일시정지 중 핀 적용 시에도 목표 좌표 및 인접 정점을 신체 캡슐 밖으로 즉시 투영해 관통 `0.00 mm`를 유지하며, 핀 동기화 성공 여부(`last_pin_sync_ok`)를 추적·보고한다.
- **Alet 실측**: 1,075정점(실크·레이스 4패널 + 48x4 벨벳 허리밴드 + 3행 허벅지 가터), 최대 신장 `< 15.0%`, 캡슐 관통 `0.00 mm`, 11번 증빙 전 42프레임 전신 피부·손가락·손톱 삼각형 교차 `0건`, NaN 0건.

### 3.6. 180 Hz 나일론 스타킹 올풀림 및 피부 압입 솔버 (`nylon_snag.rs`, `NylonSnagSolver`)
- **서브스텝**: `180 Hz` (`NYLON_SUBSTEP_TICKS = 4_000`, `dt = 1/180 s`, 최대 `24` 서브스텝).
- **컨포멀 스타킹 메시**: 각 다리의 허벅지·정강이·발 본 가중치 정점에서 `BodySkinMeshCollider::raycast_outermost` 방사 레이캐스트와 전신 피부·손가락·손톱 삼각형 비관통 투영을 적용해 `36x36` 양다리 스킨 밀착 메시(`+1.6 mm` 밀착, 외측 최대 이격 `<= 4.0 mm`, 전 36프레임 전신 피부·손가락·손톱 삼각형 교차 `0건`, Alet 기준 2,664정점)를 생성하며, 데니어(`[8, 120]`) 조절을 지원한다.
- **절차적 손상 마스크 (`256x256` RGBA8)**: UV 클릭/명령(`TriggerNylonSnag`, 최대 64건 문서 영속)으로 구멍(aperture)·세로 올풀림(run)·가로 사다리(rung) 전파, `RepairNylon` 및 Undo/Redo 완전 복구.
- **피부 압입 (`SkinDentState`)**: 멕시칸 햇(Mexican-hat) 부피 보존 피부 압입(깊이 `[0, 18] mm`, 반경 `[6, 80] mm`). 압입 중심을 대상 다리의 실제 미변형 스킨 정점에 스냅(`s == 0`)하여 실제 피부 표면 기준 설정 깊이(12번 증빙 실측 `14.000 mm`)를 달성하고 `measured_skin_dent_depth_mm`로 보고한다. 정점별 실제 뼈 가중치 기반 위상적 다리 소속 ID(`CharacterVertex.leg_id`, `@location(6)`, 왼다리 `1.0` / 오른다리 `2.0`)를 GPU 정점·프래그먼트 양쪽에 전달해 다리를 모으거나 꼬은 자세(`L_Thigh Y -19 deg`, `L_Shin Y -27 deg Z +12 deg`)와 최대 반경(`80 mm`, 깊이 `18 mm`) 압입에서도 반대쪽 다리 스타킹 및 피부 정점의 변위·AO를 `0.000 mm`로 완전 격리하며, 일시정지 중 실행 취소 시 실제 깊이 즉시 복원 및 속도 초기화.

### 3.7. 외부 모션 리타게터 및 False Ledger 무기 파지 IK (`retarget.rs`)
- **지원 포맷**:
  - `.bvh`: 골격 수직 높이 비례(수직 폭이 0인 리그는 3D/수평 오프셋 폭으로 폴백) 자동 단위 정규화(`m / dm / cm` 3종에서 3D 월드 루트 변위 오차 `< 1e-4 m`), 비정상 프레임·토큰 거부.
  - Unity `.anim`: `m_EulerCurves`, 쿼터니언 `m_RotationCurves`(구면 선형 보간 SLERP, False Ledger 분기 포함), `m_PositionCurves`, `m_ScaleCurves` 지원 및 미지원 섹션(`m_FloatCurves`, `m_PPtrCurves` 등) 기록.
- **False Ledger 전용 분기 보호**: 최상위 전용 키 10종(`Gun`, `Magazine`, `Channel Action` 등, `/` 미포함) 정확 일치 시에만 False Ledger 액션 모드로 분류해 일반 휴머노이드 계층 경로 오분류 방지.
- **내장 자산**: False Ledger `.anim` 18종(`Assets/Clips/`), 무기 `.fbx` 7종 + Base/Normal/Mask PBR 텍스처(`Assets/Weapons/`: `Pistol`, `MP7`, `Shotgun`, `Chisel`, `Grenade`, `GrenadePin`, `Shell`).
- **양손 파지 IK 및 10손가락 전수 비관통**:
  - 2-본 양팔·양다리 IK(발차기 `DoorBreach_Kick` 0.30 s 시 오른발 `> 100 mm` 리프트 검증) + 손목 그립 정렬 + Alet FBX 기본 굴곡을 반영한 10손가락 전 마디(양손 엄지 `F01..F03`, 검지·중지·약지·소지 `F02..F04`) 전방 엄지(`thumbs-forward`) 파지 및 재장전 외측 회피 궤적.
  - 무기 텔레포트 없이 실제 무기 그립 좌표 기준으로 오른손·왼손(`left_hand_attached_to_grip` 활성 시) 오차를 독립 계측(`hand_grip_err_mm < 5.0 mm`, 본 오버라이드 적용 시 사후 오차 재측정, GUI에 R/L 분리 표시).
  - 원본 Alet 전체 10손가락 15,185개 스킨 정점(다중 본 분할 가중치 `finger_w_sum > 0.0` 포함, 10손가락별 `> 500`개)에 대해 `Fire_Pistol.anim` 60프레임 및 `Reload_Pistol_Magazine.anim` 60프레임 전 구간에서 권총 탄창 코어(`|x| < 8.2 mm`, `z in [-65, -16] mm`, `y in [-115, -10] mm` 닫힌 구간) 관통 **0건** 강제.

### 3.8. VTuber 표정·립싱크·눈깜빡임·시선 솔버 (`vtuber.rs`, `VtuberSolver`)
- **표정 9종**: `neutral`, `happy`, `angry`, `sad`, `relaxed`, `surprised`, `Wink_L`, `Wink_R`, `Smug` (강도 `[0, 1]`).
- **모음 립싱크 5종**: `aa`, `ih`, `ou`, `ee`, `oh` (수동 지정 또는 다중 고조파 자동 발화, 음량 `[0, 1.5]`).
- **눈깜빡임 및 시선**: 주기 `3.4 s` / 지속 `0.16 s` 자연 깜빡임(`Wink_L`/`Wink_R` 활성 시 양안 깜빡임 자동 억제) + 2축 시선(`gaze_xy in [-1, 1]^2`), VRM 1.0 표정 및 비-VRM 폴백 모프 바인딩 모두 지원. `DeformedSubMesh::update_morphs` 단계에서도 비유한 모프 델타를 건너뛰고 `nan_count`에 누적해 정점 오염을 차단.

### 3.9. 2 m–2 um Lifted-Origin 광학 현미경 (`optics.rs`, `optics.wgsl`)
- **표본 5종 (절차적 다층 미세광학 셰이더)**: `Skin`(지문·땀구멍·2 um 각질 비늘 및 무이음 미세 주름), `Cloth`(실크 평직·3합사 꼬임·필라멘트), `Carpet`(절차적 벨벳 파일·터프트·모섬유 큐티클 근사), `Hair`(다층 원통 모발·겹친 큐티클 스케일 근사), `Iris`(10층 절차적 콜라겐 스트로마 홍채·크립트 근사).
- **7단계 줌 프리셋**: `2000`, `120`, `24`, `3.2`, `0.34`, `0.04`, `0.002 mm` (최소 시야 `2 um`, `lift_exp >= 18`, 피치 드래그·명령 공통 `[-1.4, 1.4] rad`).
- **정밀도 아키텍처**:
  - CPU `f64` 원점 분리(`split_hi_lo`) + WGSL 런타임 유니폼 `bitcast` XOR 배리어(`ds_barrier`) 기반 Knuth 무오차 덧셈(`two_sum_f32`)·하드웨어 IEEE-754 `fma(a, b, -p)` 무오차 곱셈(`two_prod_f32`) + 이중단정밀도 평면 교차(`ds_plane_hit_z`, `ds_plane_hit_y`) + 2단계 `i32` 셀 분해(`ds_cell_frac_exact_1d`, `2^24` 초과 초미세 격자 `+-26,384,653` 경계 무오차) + 5종 표본 전체 이중단정밀도 셀/위상/노이즈 분해(`ds_cell_frac_1d`, `ds_phase_mod_tau`, `ds_noise2`).
  - 실제 Vulkan GPU(`forge-render` 컴퓨트 단위 시험)에서 `pan = +-499.99999 mm`, `span = 0.002 mm`, 기울임 뷰(`yaw = 0.5 rad`, `pitch = 0.3 rad`) 조건의 셀 분해(`0.00085 mm` 및 `0.0000265 mm`), `+-26,384,653` 경계, 평면 교차 및 미세 피치(`<= 0.0042 mm`) 직접 래핑 라디안 위상 오차 `< 0.001 nm` (매크로 `0.36 mm` 직조 위상 `< 0.05 nm` 및 `< 1e-6 rad`)를 하드웨어에서 직접 검증한다.
- **A/B 비교 모드 4종**: `0` 단일 뷰, `1` 전체 vs 매크로, `2` 실제 IEEE-754 `f32` 월드 연산 vs Lifted `hi/lo` 이중단정밀도, `3` 대역제한 AA vs 무필터.
- **스케일바**: 임의 화면 폭(`1..=1600 px`)에서 패닉·우측 여백 클리핑 0건, 실제 표본 영역 휘도 검증 시 하단 스케일바 제외.

### 3.10. 240 Hz 3D 체적 사면체 Neo-Hookean XPBD FEM 솔버 (`tet_fem.rs`, `TetFem240HzSolver`)
- **서브스텝 및 체적 메시**: `240 Hz` (`SUBSTEP_TICKS = 3_000`, `dt = 1/240 s`, 5개 해부학 구역 x 3계층 피부·지방·근육 코어 = 총 **1,600 사면체 / 625 정점**).
- **Macklin & Müller (2021) XPBD Neo-Hookean 제약 및 캐릭터 결합**: 4패스 비압축(`nu = 0.494–0.495`) 정수압·편차 탄성 제약 + 골격 자세 기반 실시간 능동 근육 강성 변조(`update_active_muscle_stiffness_from_pose`) + 사후 해부학 근막 경계(후면 뼈 배리어·최대 변위 `<= 45.0 mm`) 및 `det(F) >= 0.35`·부피 오차 `< 2.0%` 볼록 수축 가드. 매 프레임 외피 체적 변위를 실제 캐릭터 스킨 정점(`apply_to_deformed_skin`, `BodySkinMeshCollider`·GPU 업로드 상류)과 GPU FEM 히트맵(`renderer.rs`)에 직접 결합하며, `SoftPhysicsPreset::Off` 및 `intensity`/`max_disp_scale`·시뮬레이션 시간 관성·서브스텝 전수 비유한 감지를 준수한다.
- **실측 검증**: 3G 충격파(60프레임)와 지속 `-10G` 직접 후면 압착(15프레임, `20 FPS`, `2.0x`, `JellyOverdrive`) 모두에서 매 내부 서브스텝 사면체 반전(`det(F) <= 0`) **0건**, 최소 `det(F) >= 0.35`, 최대 부피 오차 `< 2.0%`, 최대 변위 `<= 45.0 mm`, NaN 0건 보장.

---

## 4. 렌더링·IDE UI·조작 및 단축키 (`forge-render`, `forge-studio/src/ui.rs`)

- **5구역 도킹 레이아웃**: 좌측 씬 아웃라이너(4종 기본 프리셋 `alet_default`, `endfield_laevat`, `silver_palace_alf`, `beacon_vrm` + 파일 열기·드래그 앤 드롭·로컬 아바타 폴더·최근 목록 + 455본 검색/선택) 및 `3D 카탈로그` 브라우저 탭(빈 템플릿 `catalog_sources.json`, 사용자 로컬 경로는 `.gitignore` 대상 `catalog_sources.local.json` 분리 저장, `.glb`/`.vrm`/`.fbx`/`.obj` 즉시 로드 및 `.blend` 백그라운드 Blender 자동 변환·캐시) | 중앙 3D 뷰포트(상단) + 타임라인·실시간 5부위 파형·AI 작업 로그(하단) | 우측 7개 인스펙터 탭(연조직, 헤어·의상, 체형 14ch, 모션·무기, VTuber 표정, 2m–2um 현미경, 확장·MCP).
- **6종 셰이딩 모드**: `StandardPbr`, `EndfieldNpr`, `SilverPalace`, `FemHeatmap`(0–32 mm 및 >32 mm 색상 범례), `SolidClay`, `Wireframe`(삼각망+골격+노드+CoM+지지 다각형).
- **4종 조명 프리셋**: `Studio3Point`, `RimDramatic`, `SoftDaylight`, `LabNeutral`.
- **조작 및 단축키 (물리 키 기준, 한/영 IME 독립)**:
  - 카메라: `Unity` 프리셋(`RMB` 프리룩 + `WASD`/`QE` 비행, `Alt+LMB` 오빗, `MMB` 팬, 휠 줌) / `Blender` 프리셋 전환 지원.
  - `Ctrl+Z` 실행취소, `Ctrl+Shift+Z` / `Ctrl+Y` 다시실행, `Space` 재생/일시정지, `F` 피사체 포커스(광학 모드에서는 광학 뷰 리셋으로 격리).
  - 도구 전환(광학 모드에서는 차단, `WASD`/`QE` 비행 키와 완전 비충돌): `1` 선택, `2` 연조직 찌르기(Poke), `3` 피부 압입(SkinDent), `4` 의상 핀 당기기(ClothPin), `5` 헤어 돌풍(HairWind), `6` 본 포즈 편집(BonePose).

---

## 5. Blender 5.3 Cycles 브리지 및 외부 확장 (`cycles_bridge.rs`, `forge-mcp`)

### 5.1. Blender 5.3 Cycles 오프라인 패스트레이싱 브리지
- **실행 경로**: CLI `--render-cycles <out.png>`, GUI `확장 · MCP` 패널 백그라운드 원클릭 렌더, `--proof <dir>` 자동 증빙(`proof_17_cycles_bridge.png`).
- **좌표·재질 정합성**:
  - 오른손 Y-up → 오른손 Z-up 변환 `(x, -z, y)` (`det = +1`), 투명 오클루더·각막 셸 제외.
  - 불투명 재질 PNG 알파 강제 `255` 고정(패킹된 거칠기 마스크 오인 방지), 참조 정점 압축(미사용 정점 제거로 Blender OBJ 정점 인덱스와 1:1 일치 강제 및 불일치 시 즉시 오류), `scene_params.json`의 재질별 실제 `alpha_cutoff`·`alpha_blend`·`base_alpha` 및 정점 컬러 알파(`alpha < 1.0` 전수 보존 -> `ForgeColorAlpha` `FLOAT_COLOR` `POINT` 어트리뷰트, `character.wgsl`과 동일한 `1.0 - LESS_THAN(alpha, cutoff)` 절단식)를 Principled BSDF에 정확 반영, `AgX` 3점 조명, `transparent_max_bounces = 32`, OPTIX/CUDA 자동 선택 및 CPU 폴백.
- **보안·안정성**:
  - 스냅샷 또는 OBJ 내보내기 단계 비유한값(`nan_count > 0`) 검출 시 Blender 탐지·버전 조회·실행 전에 즉시 오류 반환(`CyclesError { message, nan_count }`).
  - 정적 Python 드라이버 + JSON 파라미터 분리(문자열 주입 차단), `resolve_sandboxed_path` 출력 경로 검증(상위 경로 `..` 및 심볼릭 링크/NTFS 정션 거부), RAII `tempfile::tempdir()` 자동 삭제, `ChildGuard` + 타임아웃(120 s / 버전 조회 10 s) + GUI 종료 시 `Drop`에서 모든 백그라운드 작업 취소·`join()` 회수.

### 5.2. 양방향 AI-Native MCP (`forge-mcp`)
- **내장 MCP 서버 (Stdio `--mcp-stdio` / 루프백 HTTP `--mcp-bridge` / `--bridge-port <port>`)**:
  - 내장 도구 10종: `forge_scene_inspect`, `forge_execute_command`, `forge_undo`, `forge_redo`, `forge_step_simulation`, `forge_capture_viewport`, `forge_save_session`, `forge_load_session`, `forge_list_external_mcps`, `forge_call_external_mcp`.
  - HTTP 브리지 보안: 127.0.0.1 바인딩, 무작위 인증 헤더(401 거부) 및 Origin 검증(403 거부), JSON-RPC 2.0 알림 204 무응답, 인증 파일 `Sessions/.mcp_bridge_token` 원자적 저장(표준출력 노출 금지).
- **외부 MCP 클라이언트 호스트 (`ExternalMcpHost`)**:
  - 신뢰 목록은 세션 파일(`.forge.json`)과 완전 분리된 로컬 `trusted_mcp_hosts.json`에만 저장(기본 비활성).
  - `call_tool_cancellable`: 50 ms 폴링 취소 + Windows 프로세스 트리 종료(`taskkill /PID /T /F`) 및 조기 종료 부모의 고아 손자 `Win32_Process` BFS 추적 종료 포함 `ChildGuard` 즉시 회수 + RAII `IoThreadsGuard`로 stdin/stdout 보조 스레드 시간 제한 명시적 `join()` 회수, MCP 2024-11-05 `initialize` → `notifications/initialized` → `tools/call` 전체 생명주기 지원.
  - 내장 모의 서버 `--mock-tripo-mcp`: Khronos glTF 2.0 4바이트 정렬 바이너리 `.glb`(6정점, 8삼각형)를 샌드박스 경로에 생성하고 `load_gltf_or_vrm_actor`로 실전 로드 검증.

### 5.3. CLI 옵션 요약 (`crates/forge-studio/src/main.rs`)
- `physics-forge-studio.exe`: 5구역 네이티브 GUI IDE 실행
- `--mcp-bridge` / `--bridge-port <port>`: GUI + 루프백 HTTP MCP 브리지(기본 `127.0.0.1:17420`)
- `--mcp-stdio`: 헤드리스 Stdio MCP 2024-11-05 서버
- `--render-cycles <out.png>`: 현재 기본 씬 Blender 5.3 Cycles 헤드리스 렌더
- `--mock-tripo-mcp`: 내장 로컬 모의 Tripo3D Stdio MCP 서버
- `--proof <dir>`: Phase 1–5 전체 자동 증빙 실행(18장 1600x960 PNG + 3200x1920 4x4 컨택트 시트 + `proof_report.json`)

---

## 6. 자동 검증 게이트 및 산출물 (`proof_report.json`, 52개 릴리스 테스트)

- **단위 테스트 (52/52 통과, 경고 0건)**: `forge-assets` 6(엔필 레바테인·실팰 알프 로컬 프리셋 포함), `forge-core` 7, `forge-mcp` 6(직접 자식·손자 트리 및 조기 종료 부모 고아 손자 프로세스 취소·잔존 0건·I/O 스레드 회수 포함), `forge-physics` 23(10종 솔버 + 3D TetFEM 3건 + 60f 연속 프레임 지터 1건 + 실크+스타킹 동시 착용 `Jogging 270f(1.55x=5.27 mm)`·`60f(1.0x=3.40 mm)`·`IdleBreath 30f` 전신 131,316삼각형 0교차 및 Near/Mid LOD 스키닝·동시 착용·Mid 홀수 슬롯 기상·풀 재사용 회귀 1건 + 체형 변경(`Preset 2->0`) 및 외부 모션(`Fire_Pistol`/`Slide`) 풀 재사용·`Weak<ForgeActor>` ABA 차단·`DeepSquat`/`JumpLand` 12프레임 전수 0교차·비리깅 시계 초기화 1건 + 멀티 액터 코스메틱 LOD 6건), `forge-render` 3(실제 Vulkan GPU 하드웨어 광학 정밀도 + 16f 연속 프레임 렌더 플리커 + 빈 화면/정지/전역 밝기 진동/어두운 배경 및 밝은 이동 물체 내부 1% 단발성 섬광 반례 8종 기각), `forge-studio` 7(미사용 정점 압축·`ForgeColorAlpha` 양분기 `COLOR_0.a` 절단 경계 Blender 실렌더 검증 + 8액션 5구역 GUI E2E 및 `[W]` 비충돌/`[2]` 도구 전환 검증 + 빈 카탈로그·매니페스트·폴더 스캔 2건 포함).
- **증빙 보고서 완결성**: `Phase3Metrics`와 `Phase5Metrics`(TetFEM 결합 스킨 정점 수·최대 변위·최소 후면 여유·3G 충격파·지속 10G 압착 원시 지표, 60f 연속 지터, 16f GPU 플리커 전체 원시 지표 11항목 — 중앙값·최소 중심화 이동·전역 밝기 진동·단발성 반전 화소 비율·최소 명암폭·최소 활성 화소 비율·활성 움직임 쌍·최대 단일 프레임 점프·4프레임 스트로브, 8액션 5구역 GUI E2E 명암폭 `>= 64`)를 모두 영속해 `overall_pass` **84개 최상위 게이트**와 플리커 내부 판정식 전수를 `proof_report.json` 단독으로 독립 재계산 가능(단, 11·12번 증빙 샷은 각각 실크 단독/나일론 단독이며 동시 착용 0교차는 `forge-physics` 회귀 테스트에서 검증). `average_fps`(실측 `21.65 FPS`, `proof_report.json` 원시값 `21.645454`)의 `fps_scope`는 정점 업로드·GPU 드로우 제출만 포함(물리 연산·PNG 인코딩 제외)함을 명시.
- **증빙 산출물 (`Captures/`)**:
  - Phase 1: `proof_01_layout_pbr.png` – `proof_08_side_squat_flatfoot.png` (8장)
  - Phase 2: `proof_09_cinder_vrm1_spring.png` – `proof_12_nylon_snag_dent.png` (4장)
  - Phase 3: `proof_13_vtuber_cinder_expr.png` – `proof_16_optics_iris_ab_split.png` (4장)
  - Phase 4: `proof_17_cycles_bridge.png` (Blender 5.3.1 Cycles) + `physics_forge_studio_contact_sheet.png` (3200x1920 4x4 시트)
  - Phase 5: `proof_18_gui_ide_e2e.png` (실제 GPU 합성 5구역 한글 도킹 IDE `1600x960` E2E 스크린샷) + `proof_report.json`.
- **알려진 비차단 제한 사항 및 향후 확장**:
  - 상용 Tripo3D 클라우드 서비스 실연동은 외부 유료 API 키가 필요해 로컬 Stdio 모의 서버(`--mock-tripo-mcp`)와 취소·스레드 회수 단위 테스트로 대체 검증되었다(원칙 10: 로컬 단독 완결성).
  - Phase 5 후속 항목(연조직 자가 접촉, 양방향 의상-피부 연성, `wgpu` Compute Shader GPU 병렬 물리, 반동 연성·SPH 습윤 물리)은 [ROADMAP_TODO.md](./ROADMAP_TODO.md)에서 관리한다.
