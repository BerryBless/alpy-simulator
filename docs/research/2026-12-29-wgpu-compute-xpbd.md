# 실증 조사: Phase 5 P5-3 (`wgpu` Compute GPU 물리 백엔드) 도입 타당성

- 날짜: 2026-12-29
- 대상 프로젝트: 얼피 시뮬레이터 (`F:\AI\Projects\physics-forge-studio-rs`)
- 결정 질문: Phase 5 첫 확장으로 `P5-3 (wgpu 30.0.2 Compute GPU 병렬 XPBD 백엔드)`를 도입할 만한가, 그리고 현재 v1.0 규모(`~1,024`정점)에도 즉시 적용할지 아니면 Phase 5 고해상도(`16,384`정점 Zero-Copy)에만 도입할지 결정한다.

추천: 고쳐서 채택 - 현재 v1.0 규모(`1,024`정점)에서는 CPU가 더 빠르므로 현행 CPU 솔버를 유지하되, Phase 5 고해상도(`16,384`정점 이상)에는 매 프레임 CPU 리드백이 없는 Zero-Copy GPU 상주 `wgpu 30.0.2` Compute 백엔드를 채택한다(RTX 4080 실측 `0.1456 ms/frame`, CPU 대비 `15.00x`, `unsafe 0`, `NaN 0`).

| 핵심 가정 | 확인 방법(명령·자료) | 관찰한 결과 | 판정 |
|---|---|---|---|
| 가정 1: `#![forbid(unsafe_code)]` 제약 하에 `wgpu 30.0.2` Vulkan WGSL Compute로 4-color XPBD를 `NaN 0`·CPU 대비 `< 1e-4 m` 오차로 실행할 수 있다 | 임시 크레이트 `%TEMP%\emp_wgpu_xpbd_probe` (`cargo run --release --offline`, RTX 4080 Vulkan, 100프레임 = 200서브스텝 = 1,600 XPBD 패스) | 경고 0·`unsafe` 0 컴파일 성공, `NaN = 0`, 1,024정점 `max_diff = 5.95e-6 m`, 16,384정점 `max_diff = 7.44e-5 m` (`< 1e-4 m`) | 맞음 |
| 가정 2: Phase 5 규모(`16,384`정점, `32,512`제약)에서 GPU Zero-Copy 컴퓨트가 목표 `< 4.0 ms/frame`을 만족하고 CPU 대비 `>= 3x` 빠르다 | 동일 4-color XPBD + 구 충돌체를 CPU 단일 스레드 vs RTX 4080 GPU Zero-Copy로 100프레임 실측 | CPU `2.1841 ms/f` vs GPU Zero-Copy `0.1456 ms/f` (`15.00x`) — 목표 `4.0 ms/f` 대비 27배 여유 | 맞음 |
| 가정 3: 현재 v1.0 규모(`1,024`정점, `1,984`제약)에서는 GPU 제출·리드백 오버헤드 때문에 CPU보다 느리거나 이득이 미미하다 | 동일 조건 `32x32` (`1,024`정점)에서 CPU vs GPU Zero-Copy vs GPU 매프레임 Readback 100프레임 실측 | CPU `0.1168 ms/f` vs GPU Zero-Copy `0.1270 ms/f` (`0.92x`) vs GPU Readback `0.2454 ms/f` (`0.48x`, CPU보다 2.1배 느림) | 맞음 |

- 원칙·목표와의 관계:
  - `docs/design-principles.md` 원칙 1(순수 Rust + `wgpu` 네이티브), 원칙 3(항상 전수 0교차·수치 정밀도 우선 — 무손실 GPU 병렬화로 성능 확보), 원칙 6(`#![forbid(unsafe_code)]`)과 일치한다.
  - 원칙 2·3(전수 0교차)을 GPU에서도 무손실로 지키려면 매 프레임 CPU 리드백 대신 피부 정점 스키닝과 121k 삼각형 공간 해시 충돌도 GPU 상주 스토리지 버퍼로 함께 이관해야 한다.
- 기존 스킬과의 관계:
  - `headless-game-balance`와 영역이 겹치지 않는다.
  - `pstack`의 `benchmark-checklist` 및 `principle-explain-the-number` 규칙과 보완 관계로, 측정 조건·하드웨어·한계를 명시하는 절차를 재사용했다.
- 한계:
  - 이번 실증은 4-color 거리 제약 + 단순 구 충돌체 기준이다. 121k 피부 삼각형 GPU 공간 해시(`Radix Sort / Atomic Bucket`) 충돌 비용, 직렬 가우스-자이델 대비 그래프 컬러링 수렴성 차이, `rayon` 멀티스레드 CPU 대비 배율은 이번 시험에서 확인 안 함이다.
- 출처:
  - `Cargo.toml` (`wgpu 30.0.2`, `pollster 1.0.3`, `bytemuck 1.25.2`, 2026-12-29)
  - `docs/ROADMAP_TODO.md` (`v1.0`, 2026-12-29)
  - `%TEMP%\emp_wgpu_xpbd_probe\src\main.rs` (Rust `1.99.1`, NVIDIA GeForce RTX 4080, Vulkan, 2026-12-29)
