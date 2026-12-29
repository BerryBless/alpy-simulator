#![forbid(unsafe_code)]

pub mod commands;
pub mod document;
pub mod ranges;
pub mod telemetry;

pub use commands::{
    ActionLogEntry, ActionSource, ApplyEffects, CommandStack, ForgeCommand, TransientImpulse,
};
pub use document::{
    BODY_CHANNEL_LABELS_KO, BODY_CHANNEL_NAMES, BODY_PRESET_NAMES, BODY_PRESET_VALUES, BodyState,
    CameraState, ClothPinSpec, ClothState, DocumentError, ExternalMcpConfig, ExternalMcpTransport,
    ForgeDocument, HairPreset, HairState, LightingPreset, MotionClipId, NavPreset, NylonSnagSpec,
    OpticsState, SOFT_REGION_LABELS_KO, SOFT_REGION_NAMES, ShadingMode, SkinDentSpec,
    SoftPhysicsPreset, SoftRegionParams, SoftTissueState, SpecimenKind, TextileKind, TimelineState,
    TrustedMcpRegistry, ViewportSettings, ViewportTool, VtuberState, verify_no_duplicate_json_keys,
};
pub use ranges::ForgeRanges;
pub use telemetry::{
    FootContactMetrics, JumpTransitionMetrics, Phase2Metrics, Phase3Metrics, Phase4Metrics,
    Phase5Metrics, ProofReport, SoftTissueTelemetry,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_keys_rejected_even_same_line_and_escaped() {
        let same_line = r#"{"schema_version": 2, "schema_version": 2}"#;
        assert!(matches!(
            verify_no_duplicate_json_keys(same_line),
            Err(DocumentError::DuplicateKey { .. })
        ));

        let escaped = r#"{"nanCount": 99, "\u006eanCount": 0}"#;
        assert!(matches!(
            verify_no_duplicate_json_keys(escaped),
            Err(DocumentError::DuplicateKey { .. })
        ));
    }

    #[test]
    fn document_roundtrip_and_atomic_save() {
        let mut doc = ForgeDocument::default();
        doc.camera.yaw_deg = 540.0;
        doc.normalize_for_save();
        assert!((doc.camera.yaw_deg - 180.0).abs() < 1e-4);

        let td = tempfile::tempdir().expect("tempdir");
        let path = td.path().join("test_session.forge.json");
        doc.save_atomic(&path).expect("atomic save");
        let loaded = ForgeDocument::load_strict(&path).expect("strict load");
        assert_eq!(doc, loaded);
    }

    #[test]
    fn unified_undo_redo_covers_human_and_ai() {
        let mut doc = ForgeDocument::default();
        let mut stack = CommandStack::default();

        stack
            .execute(
                &mut doc,
                ForgeCommand::SetShadingMode {
                    mode: ShadingMode::EndfieldNpr,
                },
                ActionSource::Human,
            )
            .unwrap();
        stack
            .execute(
                &mut doc,
                ForgeCommand::SetBodyPreset { preset_index: 2 },
                ActionSource::AiMcp {
                    client: "antigravity".into(),
                },
            )
            .unwrap();

        assert_eq!(doc.viewport.shading_mode, ShadingMode::EndfieldNpr);
        assert_eq!(doc.body.preset_index, 2);
        assert_eq!(stack.undo_len(), 2);

        stack.undo(&mut doc).unwrap();
        assert_eq!(doc.body.preset_index, 0);
        assert_eq!(doc.viewport.shading_mode, ShadingMode::EndfieldNpr);

        stack.undo(&mut doc).unwrap();
        assert_eq!(doc.viewport.shading_mode, ShadingMode::StandardPbr);

        stack.redo(&mut doc).unwrap();
        assert_eq!(doc.viewport.shading_mode, ShadingMode::EndfieldNpr);
    }

    #[test]
    fn viewport_rect_validation_strict() {
        assert!(ForgeRanges::is_valid_viewport_rect([0.16, 0.14, 0.62, 0.78]));
        assert!(!ForgeRanges::is_valid_viewport_rect([0.50, 0.10, 0.60, 0.50]));
        assert!(!ForgeRanges::is_valid_viewport_rect([f32::NAN, 0.1, 0.5, 0.5]));
        assert!(!ForgeRanges::is_valid_viewport_rect([0.0, 0.0, 0.0, 0.5]));
    }

    #[test]
    fn rejects_unknown_fields_and_deep_nesting_without_stack_overflow() {
        // Unknown field (including attempted injected external_mcp_servers!) MUST be rejected (C01 + M01)
        let mut val = serde_json::to_value(ForgeDocument::default()).unwrap();
        val.as_object_mut()
            .unwrap()
            .insert("external_mcp_servers".into(), serde_json::json!([]));
        let raw = serde_json::to_string(&val).unwrap();
        assert!(ForgeDocument::from_json_strict(&raw).is_err());

        // Deeply nested JSON (>128 levels) MUST fail gracefully without stack overflow (H06)
        let deep = format!("{}{}", "[".repeat(512), "]".repeat(512));
        assert!(verify_no_duplicate_json_keys(&deep).is_err());
    }

    #[test]
    fn failed_command_leaves_zero_partial_mutation() {
        let mut doc = ForgeDocument::default();
        let mut stack = CommandStack::default();
        let before = doc.clone();
        let res = stack.execute(
            &mut doc,
            ForgeCommand::SetSoftRegionParam {
                region_index: 0,
                intensity: Some(1.5),
                stiffness_scale: Some(f32::NAN),
                damping_scale: None,
                max_disp_scale: None,
            },
            ActionSource::Human,
        );
        assert!(res.is_err());
        assert_eq!(doc, before);
        assert_eq!(stack.undo_len(), 0);
    }

    #[test]
    fn phase2_commands_persist_in_doc_for_undo_redo_and_preserve_batch_order() {
        let mut doc = ForgeDocument::default();
        let mut stack = CommandStack::default();

        // H01: TriggerNylonSnag & ApplySkinDent MUST be recorded on CommandStack and undo cleanly!
        stack
            .execute(
                &mut doc,
                ForgeCommand::TriggerNylonSnag {
                    uv: [0.25, 0.30],
                    severity: 0.80,
                },
                ActionSource::Human,
            )
            .unwrap();
        assert_eq!(doc.cloth.nylon_snags.len(), 1);
        assert_eq!(stack.undo_len(), 1);

        // M01: Batch(RepairNylon -> TriggerNylonSnag) MUST end with the new snag, NOT repaired!
        stack
            .execute(
                &mut doc,
                ForgeCommand::Batch {
                    label: "Repair then Snag".into(),
                    commands: vec![
                        ForgeCommand::RepairNylon,
                        ForgeCommand::TriggerNylonSnag {
                            uv: [0.75, 0.42],
                            severity: 0.90,
                        },
                    ],
                },
                ActionSource::AiMcp {
                    client: "test".into(),
                },
            )
            .unwrap();
        assert_eq!(doc.cloth.nylon_snags.len(), 1);
        assert!((doc.cloth.nylon_snags[0].uv[0] - 0.75).abs() < 1e-4);

        // Undo restores previous snag at u=0.25; second Undo clears all snags!
        stack.undo(&mut doc).unwrap();
        assert_eq!(doc.cloth.nylon_snags.len(), 1);
        assert!((doc.cloth.nylon_snags[0].uv[0] - 0.25).abs() < 1e-4);
        stack.undo(&mut doc).unwrap();
        assert!(doc.cloth.nylon_snags.is_empty());

        // M12: Redo MUST restore both steps identically!
        assert!(stack.redo(&mut doc).is_some());
        assert_eq!(doc.cloth.nylon_snags.len(), 1);
        assert!((doc.cloth.nylon_snags[0].uv[0] - 0.25).abs() < 1e-4);
        assert!(stack.redo(&mut doc).is_some());
        assert_eq!(doc.cloth.nylon_snags.len(), 1);
        assert!((doc.cloth.nylon_snags[0].uv[0] - 0.75).abs() < 1e-4);

        // H01 + N02: SkinDent Undo/Redo AND bone-override clearing of stale dent!
        stack
            .execute(
                &mut doc,
                ForgeCommand::ApplySkinDent {
                    world_pos: [0.09, 0.72, 0.08],
                    depth_mm: 9.0,
                    radius_mm: 34.0,
                },
                ActionSource::Human,
            )
            .unwrap();
        assert!(doc.cloth.skin_dent.is_some());
        stack
            .execute(
                &mut doc,
                ForgeCommand::SetBoneEulerOverride {
                    bone: "M_Spine2".into(),
                    euler_deg: [5.0, 0.0, 0.0],
                },
                ActionSource::Human,
            )
            .unwrap();
        assert!(doc.cloth.skin_dent.is_none(), "N02: bone override clears stale dent");
        stack.undo(&mut doc).unwrap();
        assert!(doc.cloth.skin_dent.is_some(), "Undo restores dent cleared by bone override");
        stack.redo(&mut doc).unwrap();
        assert!(doc.cloth.skin_dent.is_none());

        // M11: PinClothVertex while silk cloth disabled MUST fail cleanly!
        let pin_err = stack.execute(
            &mut doc,
            ForgeCommand::PinClothVertex {
                world_pos: [0.0, 0.8, 0.1],
                pull_delta: [0.05, 0.0, 0.0],
            },
            ActionSource::Human,
        );
        assert!(pin_err.is_err());
    }
}
