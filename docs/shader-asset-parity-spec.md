# 실버 팰리스 · 명일방주 엔드필드 전 캐릭터 원본 대조 감사 및 수정 명세서

**문서 버전**: v1.2  
**기준 커밋 / 캐시 스키마**: `v5_orm_pose_alpha`  
**대상 범위**: 카탈로그 수록 실버 팰리스 히어로 23종 + 명일방주 엔드필드 플레이어블·주요 NPC 45종 (총 68종 전수 변환 및 `wgpu` 네이티브 실렌더 대조)

---

## 1. 감사 목적 및 검증 방법

1. 카탈로그의 실버 팰리스 23종(`G:\catalog\silver_palace\blender\*.blend`)과 엔드필드 45종(`G:\catalog\endfield\blender\chr_*_toon.blend`) 총 68종을 실제 프로덕션 변환 드라이버(`crates/forge-studio/src/catalog.rs::STATIC_BLEND_TO_GLB_DRIVER`)로 일괄 변환한다.
2. 변환된 68종 GLB를 네이티브 Rust `wgpu` 렌더러(`target/release/physics-forge-studio.exe --mcp-stdio`)로 1:1 로드·렌더링하여 공식 원본 레퍼런스(`sheet_preview.webp` 및 `*_body.png`)와 나란히 육안 대조한다.
3. 원본과 차이가 발견된 모든 항목에 대해 1차 파일·노드·버텍스·텍스처 채널 단위의 근본 원인을 특정하고, 캐릭터별 하드코딩 없이 범용 파이프라인·로더·셰이더·UI 규칙으로 수정한 뒤 재렌더링으로 해소 여부를 확인한다.

---

## 2. 발견된 원본 대비 차이 및 근본 원인 명세 (총 12건)

| ID | 영향 범위 | 증상 (원본 대비 차이) | 1차 근본 원인 | 적용된 범용 수정 |
|---|---|---|---|---|
| **P-01** | 실버 팰리스 22종 (알프 제외 전원) | 금속 갑옷·의상이 반사 없는 밋밋한 복숭아빛 피부처럼 렌더링됨 | `crates/forge-assets/src/model.rs`에서 `lower.contains("body") && !lower.contains("alfdefault")`가 `MI_*_Body01_*` 의상·갑옷 슬롯을 `SurfaceRole::Skin`으로 오분류 | `!lower.starts_with("mi_")`로 변경하여 UE5 `MI_*` 의상 슬롯은 PBR 의상/갑옷 경로로, `Skin01`만 피부 경로로 분리 |
| **P-02** | 실버 팰리스 23종 · 엔드필드 45종 전원 | 카탈로그 `.blend` 변환 시 금속·거칠기·AO 질감이 소실되어 평면적 플라스틱처럼 보임 | `catalog.rs` 변환 드라이버가 실버 팰리스 `_MRA`와 엔드필드 `_P` 텍스처를 연결하지 않고 고정값(`Metallic=0.08, Roughness=0.52`)을 기록 | 실버 팰리스 `_MRA`(실측 ORM 순서: `R=AO, G=Rough, B=Metal`)와 엔드필드 `_P`(`R=Metal, B=AO, A=Smooth -> ORM(B, 1-A, R)`)를 표준 glTF 2.0 ORM(`metallicRoughnessTexture` + `occlusionTexture`)으로 자동 패킹·연결 |
| **P-03** | 실버 팰리스 23종 전원 | 미세 표면 음영과 요철 방향이 원본과 반대로 보임 | UE5 원본 `_N` 노멀맵은 DirectX(Y-down) 규격이나 기존 변환기가 Blender의 `1 - G` 반전 노드를 제거하고 그대로 내보냄 | 실버 팰리스(`MI_*`) 및 그린 반전 그래프 감지 시 `ny = -ny`로 OpenGL(Y-up) 정규화 변환 후 패킹 |
| **P-04** | 엔드필드 45종 전원 | 피부·의상에 거친 얼룩 노이즈가 발생하거나 LUT 램프가 알베도로 잘못 입혀짐 | (1) BC5 2채널 RG 노멀맵의 `B=0` 채널이 정규화 시 20배 증폭됨. (2) `pick_tex`가 `T_actor_common_*_lut_D.png`를 캐릭터 본체 `_D.png`보다 먼저 선택할 위험 존재 | (1) WGSL 셰이더(`character.wgsl`)와 변환 드라이버 양쪽에서 `B < 0.15` 시 `nz = sqrt(1 - nx^2 - ny^2)` 복원, `_HN` 분할 헤어 노멀 제외. (2) `_lut`, `_rd`, `_rs`, `common_*`를 알베도 후보에서 영구 제외 |
| **P-05** | 실버 팰리스 23종 · 엔드필드 45종 | 흰색 갑옷·스타킹이 누렇게 변색되거나 불규칙한 어두운 패치 발생 | UE5/Unity 애니 리그의 `_UE_COLOR_0` 정점 컬러는 외곽선 두께·음영 바이어스 데이터(평균 `B=0.50, A=0.50`)이나 glTF `COLOR_0`으로 내보내져 알베도와 곱해짐 | 변환 드라이버에서 미사용 정점 컬러 속성을 제거하고 `export_vertex_color="NONE"`으로 내보내어 비알베도 데이터가 `COLOR_0`을 오염시키지 않게 차단 |
| **P-06** | 실버 팰리스 `Gratia_Default` | 허벅지 표면에 들쭉날쭉한 회색 삼각형 Z-파이팅 클리핑 발생 | `SK_GratiaDefault_C_Body01`에 동일 허벅지 좌표(`z=[0.804, 1.263]` vs `[0.836, 1.263]`, 반경 차 1.3 mm)의 `MI_GratiaDefault_C_Body01_A04`(2,872면)와 `MI_GratiaDefault_C_Equip01_B02`(2,746면) 전투 조건부 오버레이가 동시 존재 | 동일 메시에서 `Body01_A04`와 6면 바운딩 박스가 4.5 cm 이내로 중첩되는 중복 `Equip*_B02` 슬롯을 bmesh로 자동 제거 |
| **P-07** | 실버 팰리스 `Gratia_Default` | 다리 뒤로 불투명한 무지개색 장막이 길게 늘어짐 | `MI_GratiaDefault_C_Equip01_C`는 UE5 `MSM_Unlit / BLEND_Translucent` 왜곡 VFX 리본(`T_FX_Color_255` 무지개 LUT)이나 기존 변환기가 불투명 알베도로 강제 출력 | 실 확산(`_D`) 텍스처 없이 `T_FX_Color_*` VFX LUT만 가진 `BLENDED` 슬롯을 자동 제거 |
| **P-08** | 실버 팰리스 `Ashley_Default`, `Morgane_Default`, 레이스·프릴 의상, 엔드필드 `chr_0035`(리노) 스타킹 | 애슐리 머리 위 불투명 회색 덩어리, 모르간 모자 베일 불투명화, 레이스 경계 뭉개짐, 리노 스타킹(`cloth_02`) 알파 클립 소실 | (1) `Hair01_B`/`Hair01_BS`가 `BSDF_TRANSPARENT` 단독 재질인데 불투명 기본 회색으로 치환됨. (2) `BLENDED` 및 `BLEND_Masked` 알파 컷아웃(`albedo.Alpha`) 미연결. (3) 엔드필드 `M_actor_liino_cloth_02`는 공유 텍스처(`T_actor_liino_cloth_01_D.png`)에서 슬롯 UV 전체 알파가 `0.055–0.216`(비컷아웃 시어 블렌드 채널)인데 이미지 전체 기준으로 `ALPHA_CLIP(0.333)` 적용 시 다리 전체가 탈락 | (1) 순수 `Transparent` 전용 슬롯 자동 제거. (2) `BLENDED`는 알파 블렌드 유지. (3) 컷아웃 판정을 슬롯별 실제 사용 UV 픽셀로 한정하고 불투명(`>=0.50`) 비율 `>=15%` 및 컷아웃(`<0.45`) 비율 `0.5%–85%`를 모두 만족할 때만 `ALPHA_CLIP(0.333)` 적용 |
| **P-09** | 실버 팰리스 스타킹 착용 11종 전원 (`Alf`, `Gratia`, `Cynthia`, `Susan`, `Bentham`, `Cordelia`, `Faessy`, `Munin`, `Ashley_World` 등) | (1) 근접 확대 시 뭉개진 핑크 플라스틱 질감. (2) 1차 셰이더 수정 후 흑색 스타킹 캐릭터 5종의 다리가 회백색으로 탈색됨 | (1) UE5 `Detail NormalMap` (`T_Common_Detail_Stocks02_N`, FFT 실측 `912 x 888` 사이클/UV) 및 이중 이방성 광택 누락. (2) `shade_silk_stocking`이 흰 스타킹 기준 `#BBBFD2` 림 색상을 고정 적용 | `character.wgsl::shade_silk_stocking`에 `1240 x 1120 / UV` `fwidth` 대역제한 30D 미세 니트 직조 + 알베도 휘도 기반 명/암 자동 분기(백색 진주빛 림 vs 흑색 벨벳 딥블랙 림) + 이중 이방성 실크 광택 구현 |
| **P-10** | 엔드필드 주요 NPC 3종 (`chr_0002_endminmunmasked`, `chr_0003_endminfunmasked`, `chr_0037_chenpast`) | 캐릭터가 바닥에 90도 눕거나 지하 `-1 m`로 가라앉음 | 최상위 `EMPTY *_postmodel`이 `+90도 X` 회전을 가진 채 하위 Z-up 메시가 `rot_x=0`이고, 아마추어 `Bip001_Pelvis`에 상쇄용 포즈 오프셋(`loc=(-0.94, -0.99, 0), rot=-90도`)이 결합되어 glTF Y-up 내보내기 시 캐릭터가 바닥 아래로 전도됨 | 변환 드라이버에서 `pelvis`/`hips`/`root`/`bip001` 포즈 본의 비정상 오프셋(`loc > 0.20 m` 또는 `|w| < 0.85`)을 초기화할 때, 자식 메시가 이미 Z-up(`rot_x ≈ 0`)인 상위 `+90도 X` `EMPTY` 래퍼 회전도 함께 `(0, 0, 0)`으로 쌍 정규화(정상 A-포즈 상완 회전은 보존) |
| **P-11** | 엔드필드 `chr_0031`(미브), `chr_0035`(리노), `chr_0038`(푸치나) | (1) 바닥 아래 묻힌 대검/검(`S_wpn_*`) 때문에 캐릭터가 공중 `+0.5 m`에 뜸. (2) 리노 다리 앞에 스킬 소환 메카 파츠(`_skill_`) 노출 | 캐릭터 `.blend`에 분리된 무기(`S_wpn_*`), 스킬 소환 파츠(`_skill_`), 빈 `vfxpart`/`DefaultHGMaterial` 메시가 visible 상태로 포함됨 | 변환 드라이버에서 `s_wpn_*`, `_skill_`, `vfxpart`, `hairshadow`, `eyeshadow`, `shadowproxy`, `DefaultHGMaterial` 메시를 자동 제외 |
| **P-12** | 스튜디오 UI 상단 바 및 카탈로그 연동 | (1) 드롭다운 화살표 `▾`가 Windows 기본 글꼴에서 네모(`□`)로 깨짐. (2) 카탈로그에서 모델 로드 시 타 게임 셰이더가 유지됨 | (1) `U+25BE` 미지원 글리프 사용. (2) 카탈로그 로드 시 출처별 기본 셰이더 자동 전환 누락 | (1) 상단 메뉴 버튼에서 미지원 기호 제거. (2) 카탈로그에서 실버 팰리스/엔드필드 모델 로드 시 각각 `SilverPalace` / `EndfieldNpr` 셰이더 자동 적용 및 캐시 키 `v5_orm_pose_alpha`로 구버전 캐시 자동 무효화 |
| **P-13** | 엔드필드 `chr_0011`(자이히) · 실버 팰리스 `Faessy_Default`(페시) 앞머리 알파 컷아웃 | 자이히·페시 앞머리 중앙에 들쭉날쭉한 구멍이 뚫려 오른쪽 눈 위 머리카락이 끊겨 보임 | 엔드필드 `T_actor_seraph_hair_01_D`(최소 알파 `43/255`)와 실버 팰리스 `T_FaessyDefault_Hair01_A_D`(최소 알파 `19/255`)의 알파 채널은 투명 컷아웃이 아닌 이방성·음영 마스크이나 `a < 0.45` 조건만으로 `ALPHA_CLIP(0.333)` 적용 | `catalog.rs` 컷아웃 판정에 실제 투명 픽셀 비율(`a < 0.06`, `> 0.5%`) 조건 추가 및 `gltf_loader.rs` 런타임에서도 `alpha < 16` 픽셀이 0개인 `MASK` 재질을 자동으로 불투명(`cutoff = -1.0`) 강등 처리 |

---

## 3. 전수 검증 결과 요약

- **변환 성공률**: 실버 팰리스 **23/23 (100%)** + 엔드필드 **45/45 (100%)** = 총 **68/68** 오류 0건.
- **네이티브 `wgpu` 실렌더 성공률**: **68/68 (100%)**, 모든 캐릭터 명암 범위(`luma_span`) 기준 충족 및 원본 레퍼런스 나란히 육안 대조 완료.
- **참고 사항 (정적 메시 범위 외 인게임 VFX)**: `Ashley_Default`의 불꽃 리본, `chr_0030_zhuangfy_ult`의 파티클 오라 등 UE5/Unity 런타임 파티클(Niagara/VFX Graph) 효과는 정적 스켈레탈 메시 자산에 포함되지 않으며, 정적 캐릭터 메시·재질·실루엣·색상·스타킹·금속감 기준 68종 전부 원본과 정합한다.

---

## 4. 전 캐릭터 범용 6대 뷰포트 작업 도구 통합 (`[1]`–`[6]`)

`crates/forge-physics/src/rig_resolver.rs::UniversalRigMap` 도입을 통해 알레트(FBX), 실버 팰리스(UE5 `pelvis`/`thigh_l`/`calf_l`/`chest_1_l`/`dyn_*`), 엔드필드(`Bip001_*`/`xiong_*`/`dress_base_*`), VRM 1.0(`VRMC_springBone` 및 `humanoid_bones`), Mixamo·카탈로그 일반 모델 전부에 6대 뷰포트 작업 도구가 동일하게 동작한다.

| 단축키 | 도구 | 전 캐릭터 범용 동작 규칙 |
|---|---|---|
| **`[1]`** | 선택 (본 선택) | 스키닝 본 우선 + 비스키닝 본 폴백 레이캐스트로 모든 스켈레톤의 본 선택 지원 |
| **`[2]`** | 찌르기 (연조직 터치·흔들기) | 1단계로 실제 해부학적 연조직 본(`chest_1/2_l/r`, `xiong_L/R`, `dyn_body_thigh*`, `*breast*`, `*butt*`, `*belly*` 등) 자동 바인딩, 전용 지글 본이 없는 부위·리그(예: VRM 1.0, 일반 GLB)는 2단계 표면 고정 가상 240 Hz 연조직 노드를 자동 생성해 가우시안 방사형 정점 변형 및 히트맵 실시간 반영 |
| **`[3]`** | 압입 (피부 눌림 + Shift+클릭 스타킹 찢김·올풀림) | (1) `UniversalRigMap` 기반 다리 본 서브트리 분류로 모든 리그에서 단측 다리 H-04 격리(`target_leg_id = 1.0/2.0`) 및 상체·몸통·팔·볼 일반 압입(`target_leg_id = 3.0`) 지원. (2) WGSL 셰이더에서 피부(`Skin`), 내장 스타킹(`Stocking`), 밀착 의상(`Fabric`/`Silk`), 얼굴(`Face`)에 멕시칸햇 변형과 크리즈 AO 적용. (3) `Shift+좌클릭` 시 페시·자이히·알프처럼 자체 스타킹·타이츠를 착용한 캐릭터는 외래 검은 오버레이를 덮지 않고 포즈 불변 `leg_uv`와 캐릭터 자체 피부 톤 샘플링을 통해 **본인 스타킹 메시를 셰이더에서 직접 찢고 세로 올풀림·가로 횡사·말린 가장자리를 표현**(외곽 플레어 스커트는 다리 중심 반경 15.5 cm 초과 가드로 제외). 맨살 다리 캐릭터(알레트·레바테인·비컨)는 나일론 스타킹 자동 활성화 후 올풀림 즉시 적용 |
| **`[4]`** | 의상 핀 (정점 고정·당기기) | XPBD 실크 의상 활성 시 정점 고정·당기기 유지(착의 캐릭터는 외곽 드레스·망토·무기와의 비정상 폭발 투영 차단). 비활성 시 클릭한 메시 정점의 스킨 가중치로 캐릭터 자체 스커트·드레스·망토·리본·헤어 동적 체인(`HairChainSolver` / `VrmSpringBoneSolver`)을 직접 찾아 잡아 당기며, 마우스를 놓으면 120 Hz 탄성으로 자연 복귀(자체 체인이 있는 착의 캐릭터에 외래 붉은 실크 드레스를 자동 생성하지 않음) |
| **`[5]`** | 바람 (머리카락·의상 돌풍) | `HairChainSolver`(머리카락 + 실버 팰리스/엔드필드 스커트·리본·소매·드레스·망토·꼬리 체인 + 골반·허벅지 충돌 캡슐 보강), `VrmSpringBoneSolver`, `SilkClothSolver` 3종 솔버 전체에 실시간 연속 돌풍 임펄스 동시 전달 및 비활성 시 자동 활성화 |
| **`[6]`** | 본 포즈 (3축 회전) | 미선택 상태에서 클릭 시 즉시 본 자동 선택, 일반 드래그 X/Y 회전 및 `Shift+드래그` Z 롤 회전으로 모든 리그 본 회전 편집 지원 |
