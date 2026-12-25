use protocol::wire::*;
use protocol::{SimilarityFrame, TimeScales};
use std::path::PathBuf;

fn main() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("golden_vectors");
    let cases: [(&str, Packet); 7] = [
        (
            "gns3_orbital.bin",
            Packet {
                world: 0,
                tick: (1u64 << 54) + 7,
                body: PacketBody::Orbital(OrbitalPacket {
                    sea_level_m: -0.25,
                    t_star_k: 5778.0,
                    luminosity: 0.91,
                    subsolar: [1.0, 0.0, 0.0],
                    tau_dust: 0.05,
                    tau_so2: 0.01,
                    ch4_co2_ratio: 0.08,
                    frame: Some(SimilarityFrame::default()),
                    clocks: Some(TimeScales::default()),
                    cells: vec![OrbitalCellWire {
                        cell: 17,
                        temp_ck: 28550,
                        elev_mm: -4200,
                        ice_mm: 0,
                        biomass_q: 1200,
                        albedo_q: 24,
                        cloud_q: 88,
                        precip_q: 450,
                        flow_uv: [12, -5],
                        wind_uv: [-18, 4],
                    }],
                }),
            },
        ),
        (
            // `gns3_macro.bin` is a version 2 packet; this encoder can no longer write one.
            "gns3_macro_v3.bin",
            Packet {
                world: 0,
                tick: 200_000,
                body: PacketBody::Macro(MacroPacket {
                    organisms: vec![OrganismWire {
                        id: 42,
                        genome_hash: 0xdead_beef_cafe_babe,
                        cell: 17,
                        pigment_nm: 665,
                        chromo_rgba: [40, 190, 95, 220],
                        biolum_rgb: [10, 220, 255],
                        gut_fill_q: 140,
                        atp_norm_q: 200,
                        nodes: vec![NodeWire {
                            pos: [0.0, 0.01, -2.5],
                            radius_m: 0.012,
                            parent: 255,
                            v_mem_q: -70,
                            mineral_q: 45,
                            tissue: [80, 10, 30, 40, 25, 35, 20, 15],
                        }],
                        webs: vec![[0, 1, 2]],
                    }],
                    flora: vec![
                        FloraWire {
                            id: 7,
                            cell: 17,
                            pos: [0.2, -0.1, -3.0],
                            modes: [0.05, -0.02, 0.01, 0.0],
                            local_flow: [0.1, 0.0, 0.0],
                            organism_id: 42,
                            nodes: vec![],
                            sway_max_m: 0.0004,
                            sway_q: vec![[90, 0, -3], [127, 0, -5]],
                        },
                        FloraWire {
                            id: 8,
                            cell: 17,
                            pos: [0.4, 0.1, -3.0],
                            modes: [0.0, 0.01, 0.0, 0.0],
                            local_flow: [0.1, 0.0, 0.0],
                            organism_id: 0,
                            nodes: vec![
                                FloraNodeWire {
                                    pos: [0.4, 0.1, -2.9],
                                    radius_m: 0.004,
                                    parent: 255,
                                },
                                FloraNodeWire {
                                    pos: [0.41, 0.1, -2.8],
                                    radius_m: 0.003,
                                    parent: 0,
                                },
                            ],
                            sway_max_m: 0.01,
                            sway_q: vec![[40, 0, 0], [127, 0, -20]],
                        },
                    ],
                    props: vec![PropWire {
                        id: 99,
                        kind: 1,
                        pos: [0.3, 0.0, -4.0],
                        vel: [0.0, 0.0, 0.0],
                        radius_m: 0.015,
                        holder_id: 42,
                    }],
                }),
            },
        ),
        (
            "gns3_geology.bin",
            Packet {
                world: 0,
                tick: 200_000,
                body: PacketBody::Geology(GeologyPacket {
                    impact_stage: 3,
                    crater_cell: 512,
                    crater_diam_m: 4.5,
                    shockwave_r_m: 12.0,
                    tsunami_amp_m: 1.25,
                    cells: vec![GeologyCellWire {
                        cell: 512,
                        elev_mm: 12_400,
                        plate_id: 2,
                        flags: 0b011,
                        age_kyr: 45_000,
                        orogeny_q: 1800,
                        river_q: 0.45,
                        lava_flux: 0.12,
                        lava_temp_k: 1250.0,
                        ash_q: 320,
                    }],
                }),
            },
        ),
        (
            "gns3_weather.bin",
            Packet {
                world: 0,
                tick: 200_000,
                body: PacketBody::Weather(WeatherPacket {
                    cells: vec![WeatherCellWire {
                        cell: 17,
                        precip_mm_h: 2.5,
                        snow_frac_q: 0,
                        rh_q: 210,
                        wind_uv: [1.5, -0.5],
                        cloud_tau: 3.2,
                        wave_h_m: 0.35,
                    }],
                }),
            },
        ),
        (
            "gns3_microscopy.bin",
            Packet {
                world: 2,
                tick: 210_000,
                body: PacketBody::Microscopy(MicroscopyPacket {
                    host_id: 42,
                    probe_a: 0x1122_3344_5566_7788,
                    probe_b: 0x8877_6655_4433_2211,
                    self_tag: 0xa54f_f53a_5f1d_36f1,
                    memory_slots: [1, 2, 3, 4, 5, 6, 7, 8],
                    voxels: vec![MicroVoxelWire {
                        pos_local: [0.0, 0.0, 0.0],
                        radius_m: 0.01,
                        dapi_tissue: 0.85,
                        cy5_immune: 0.4,
                        loads: vec![(3, 0x0f0f_f0f0_1234_5678, 12.5)],
                    }],
                }),
            },
        ),
        (
            "gns3_acoustic.bin",
            Packet {
                world: 0,
                tick: 200_000,
                body: PacketBody::Acoustic(AcousticPacket {
                    organism_id: 42,
                    sound_lr: [[0.1; 8], [0.2; 8]],
                    bearing_rad: -0.35,
                    ild: -1.5,
                    itd: 0.00012,
                    electro: [0.01, -0.02, 0.0],
                    magnetic: [0.2, 0.0, -0.4],
                    emitters: vec![EmitterRingWire {
                        pos: [1.0, 0.0, -2.0],
                        radius_m: 2.5,
                        bands: [0.5; 8],
                    }],
                }),
            },
        ),
        (
            "gns3_predictive.bin",
            Packet {
                world: 0,
                tick: 200_000,
                body: PacketBody::Predictive(PredictivePacket {
                    organism_id: 42,
                    efference_err: 0.04,
                    exafference_err: 0.31,
                    mod_da: 0.25,
                    mod_ne: 0.18,
                    weight_delta_norm: 0.012,
                    eye_hexels: [0.25; 16],
                    s_t: vec![0.5, -0.25, 0.1, 0.0],
                    s_hat_t: vec![0.45, -0.2, 0.12, 0.02],
                    e_t: vec![0.05, -0.05, -0.02, -0.02],
                }),
            },
        ),
    ];
    for (name, p) in &cases {
        let enc = p.encode().expect("encode");
        assert_eq!(&Packet::decode(&enc).expect("decode"), p);
        std::fs::write(dir.join(name), &enc).expect("write");
        println!("wrote {} ({} bytes)", name, enc.len());
    }
}
