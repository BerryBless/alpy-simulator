# 프로젝트 목표 (Project Goals)

전체 목표: 3D 비전문가와 AI 에이전트가 Unity식 조작으로 캐릭터·의상·연조직·모션·2 m부터 2 um까지 광학을 실시간 편집·시뮬레이션·Cycles 렌더하고, 항상 전수 0교차와 수치 정밀도를 만족하는 전문가급 결과를 재현할 수 있다.
상태: 초안 (우선순위 기준 "항상 전수 0교차 정밀도 우선" 및 MIT 공개·독립 감사 PASS는 확정)
근거: 2026-12-28–29 사용자 발언, `docs/FUNCTIONAL_SPEC.md`, `Captures/proof_report.json`

| 대상 | 성공한 모습 | 재는 방법 | 현재 값 (2026-12-29) | 목표값 |
|---|---|---|---|---|
| 전체 | 비전문가 조작 + 전수 0교차·수치 정밀도 + 독립 감사 PASS + MIT 퍼블릭 공개 | `cargo test --workspace --release --locked`, `--proof Captures`, Astra `max+fast` 감사, 17장 육안 검수 | 테스트 `36/36`(경고 0), `overall_pass: true`(64/64), `NaN 0`, `unsafe 0`, GUI 수동 체감 `미측정` | 독립 감사 `VERDICT: PASS` · 전수 0교차 정밀도 최우선 · MIT 퍼블릭 공개(확정) |
| `forge-core` | 인간·AI 명령이 동일 트랜잭션 Undo/Redo로 부분 변경 없이 동작 | `forge-core` 단위 테스트 + `proof_report.json` 세션·Undo 왕복 | `7/7` 통과, `session_roundtrip_ok: true`, `undo_redo_ok: true` | 실패 시 부분 변경 0건(초안) |
| `forge-assets` | FBX·VRM 1.0·glTF 2.0·BVH·`.anim`·무기가 악성 입력에도 안전 로드 | `forge-assets` 단위 테스트 + `proof_report.json` 자산 집계 | `5/5` 통과, Alet `110,891`정점/`455`본, 클립 `18`종·무기 `7`종 로드 | 파서 패닉·OOM 0건(초안) |
| `forge-physics` | 9종 솔버 + 멀티액터 LOD가 전 프레임 전수 0교차·수치 안정 유지 | `forge-physics` 17개 테스트(42f/36f 전신 삼각형 교차, 1,890f 모발, 15,185 손가락 정점) + `proof_report.json` | `17/17` 통과, 실크 신장 `9.39%`·교차 `0`, 살눌림 실측 `14.0 mm`, 모발 `<= 0.05 mm`, 스쿼트 이격 `0.009 mm` | 전수 교차 `0건` · `NaN 0` (확정) / 실크 신장 `< 15%`(초안) |
| `forge-render` | 6종 셰이딩 + 2 m부터 2 um 광학이 실제 GPU에서 정밀·무결함 출력 | `forge-render` 실제 RTX 4080 Vulkan 컴퓨트 테스트 + 17장 원본 PNG 육안 검수 | `1/1` 통과(`ds_plane_hit_z < 0.001 nm`, `-26,384,653` 경계 일치), 17장 `1600x960` 육안 통과, 드로우 제출 평균 `15.07 FPS`(물리·PNG 제외) | 2 um 오차 `< 0.001 nm` · 시각 결함 0건(초안) |
| `forge-mcp` | AI 에이전트가 인증·샌드박스 경계 안에서 씬 검사·조작·외부 MCP 호출 | `forge-mcp` 단위 테스트 + `proof_report.json` MCP·모의 외부 서버 왕복 | `3/3` 통과, `mcp_roundtrip_ok: true`, `ext_mcp_roundtrip_ok: true`(6정점 GLB), 상용 Tripo3D 클라우드 실연동 `미측정` | 인증/Origin 우회 0건 · 취소 즉시 회수(초안) |
| `forge-studio` | 5구역 도킹 IDE·Cycles 5.3 브리지·17장 증빙·로그 마스킹 무결 동작 | `forge-studio` 단위 테스트 + `--proof` + `Tools/MaskLogs.ps1 -VerifyOnly` + GUI 실사용 | `3/3` 통과, Cycles `1600x960`(명암폭 `229`), 4x4 시트 `3200x1920`, `MaskLogs hits=0`, 대화형 GUI E2E `미측정` | `MaskLogs hits=0` · Cycles 무결함(초안) |

## 하위 시스템의 기여
- `forge-core`: 인간·AI 공통 명령과 원자적 Undo/Redo·세션 영속으로 작업 신뢰성 보장.
- `forge-assets`: 상용·표준 3D 포맷(FBX/VRM 1.0/glTF 2.0/BVH/`.anim`)을 엔진 종속 없이 직접 공급.
- `forge-physics`: 9종 솔버와 실시간 피부 삼각형 공간 충돌기로 전수 0교차·수치 안정 핵심 가치 달성.
- `forge-render`: 6종 셰이딩과 2 m부터 2 um까지 Lifted-Origin 이중단정밀도 GPU 광학으로 전문가급 시각 검증 지원.
- `forge-mcp`: AI 에이전트 협업 및 외부 3D 생성 MCP 도구 확장성 제공.
- `forge-studio`: 비전문가용 Unity식 5구역 IDE와 Blender 5.3 Cycles 오프라인 브리지·증빙 파이프라인 통합.

## 목표가 아닌 것
- Unity 또는 Unreal 런타임 종속 구현 (2026-12-28 사용자 결정)
- HTML / Three.js 기반 웹 뷰어 구현 (2026-12-28 사용자 결정)
- Claude 모델 사용 (2026-12-28 사용자 결정: "클로드는 절대 쓰지마")
- 서드파티 비-MIT 자산(`Assets/`)·로컬 토큰·증빙 캡처의 퍼블릭 GitHub 배포 (2026-12-29 MIT 공개 결정)
