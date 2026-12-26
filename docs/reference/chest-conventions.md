<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Chest regions and types

These are the values of `Resources/ChestConventions.xml`, which both the C++ and the Python code read. A voxel of a label map is `type * 256 + region`. See [label maps](../concepts.md#label-maps).

## Regions

| Value | Name | Part of | Color |
| --- | --- | --- | --- |
| 0 | `UndefinedRegion` |  | `#000000` |
| 1 | `WholeLung` |  | `#6b61bf` |
| 2 | `RightLung` | `WholeLung` | `#42a31a` |
| 3 | `LeftLung` | `WholeLung` | `#cc1c5c` |
| 4 | `RightSuperiorLobe` | `RightLung` | `#f00000` |
| 5 | `RightMiddleLobe` | `RightLung` | `#0dff00` |
| 6 | `RightInferiorLobe` | `RightLung` | `#0f00ff` |
| 7 | `LeftSuperiorLobe` | `LeftLung` | `#f7ff00` |
| 8 | `LeftInferiorLobe` | `LeftLung` | `#14ffff` |
| 9 | `LeftUpperThird` | `LeftLung`, `UpperThird` | `#f20808` |
| 10 | `LeftMiddleThird` | `LeftLung`, `MiddleThird` | `#f2e308` |
| 11 | `LeftLowerThird` | `LeftLung`, `LowerThird` | `#0857f2` |
| 12 | `RightUpperThird` | `RightLung`, `UpperThird` | `#0fe8e8` |
| 13 | `RightMiddleThird` | `RightLung`, `MiddleThird` | `#ff00e8` |
| 14 | `RightLowerThird` | `RightLung`, `LowerThird` | `#576917` |
| 15 | `Mediastinum` | `OutsideLung` | `#000f00` |
| 16 | `WholeHeart` | `OutsideLung` | `#001200` |
| 17 | `Aorta` | `OutsideLung` | `#001400` |
| 18 | `PulmonaryArtery` | `Mediastinum` | `#001700` |
| 19 | `PulmonaryVein` |  | `#000003` |
| 20 | `UpperThird` | `WholeLung` | `#000005` |
| 21 | `MiddleThird` | `WholeLung` | `#000008` |
| 22 | `LowerThird` | `WholeLung` | `#00000a` |
| 23 | `Left` |  | `#fc0000` |
| 24 | `Right` |  | `#00fc00` |
| 25 | `Liver` | `OutsideLung` | `#a85c66` |
| 26 | `Spleen` | `OutsideLung` | `#ffff03` |
| 27 | `Abdomen` | `OutsideLung` | `#ff8003` |
| 28 | `Paravertebral` | `OutsideLung` | `#ff8203` |
| 29 | `OutsideLung` |  | `#7d7d7d` |
| 30 | `OutsideBody` |  | `#7d7d80` |
| 31 | `Skeleton` | `OutsideLung` | `#7d7d82` |
| 32 | `Sternum` | `Skeleton` | `#7d7d85` |
| 33 | `Humeri` | `Skeleton` | `#7d7d87` |
| 34 | `LeftHumerus` | `Left` | `#7d7d8a` |
| 35 | `RightHumerus` | `Right` | `#7d7d8c` |
| 36 | `Scapulae` | `Skeleton` | `#7d7d8f` |
| 37 | `LeftScapula` | `Left` | `#7d7d91` |
| 38 | `RightScapula` | `Right` | `#7d7d94` |
| 39 | `Hila` | `Mediastinum` | `#7d7d96` |
| 40 | `LeftHilum` | `Left` | `#7d7d99` |
| 41 | `RightHilum` | `Right` | `#7d7d9c` |
| 42 | `Kidneys` | `OutsideLung` | `#7d7d9e` |
| 43 | `LeftKidney` | `Left` | `#7d7da1` |
| 44 | `RightKidney` | `Right` | `#7d7da3` |
| 45 | `AscendingAorta` | `Aorta` | `#7d7da6` |
| 46 | `TransversalAorta` | `Aorta` | `#7d7da8` |
| 47 | `DescendingAorta` | `Aorta` | `#7d7dad` |
| 48 | `LeftSubclavian` | `Left` | `#7d7db0` |
| 49 | `RightSubclavian` | `Right` | `#7d7db2` |
| 50 | `LeftCoronaryArtery` | `Left` | `#7d7db5` |
| 51 | `Spine` | `Skeleton` | `#7d7db8` |
| 52 | `LeftVentricle` | `WholeHeart` | `#7d7dba` |
| 53 | `RightVentricle` | `WholeHeart` | `#7d7dbd` |
| 54 | `LeftAtrium` | `WholeHeart` | `#7d7dbf` |
| 55 | `RightAtrium` | `WholeHeart` | `#7d7dc2` |
| 56 | `LeftPectoralis` | `Pectoralis` | `#7d7dc4` |
| 57 | `RightPectoralis` | `Pectoralis` | `#7d7dc7` |
| 58 | `Trachea2` | `Mediastinum` | `#7d7dc9` |
| 59 | `LeftMainBronchus` | `Mediastinum` | `#7d7dcc` |
| 60 | `RightMainBronchus` | `Mediastinum` | `#7d7dcf` |
| 61 | `Esophagus` | `Mediastinum` | `#7d7dd1` |
| 62 | `LeftChestWall` | `OutsideLung` | `#7d7dd4` |
| 63 | `RightChestWall` | `OutsideLung` | `#7d7dd6` |
| 64 | `LeftDiaphragm` | `OutsideLung` | `#7d7dd9` |
| 65 | `RightDiaphragm` | `OutsideLung` | `#7d7ddb` |
| 66 | `Hiatus` | `OutsideLung` | `#7d7dde` |
| 67 | `Pectoralis` | `OutsideLung` | `#7d7de0` |
| 68 | `SpinalCord` | `Spine` | `#7d7de3` |
| 69 | `SuperiorMesentericArtery` |  | `#7d7de6` |
| 70 | `Pancreas` |  | `#7d7de8` |
| 71 | `PancreasHead` | `Pancreas` | `#7d7deb` |
| 72 | `LeftAnteriorChestWall` | `LeftChestWall` | `#7d7dd5` |
| 73 | `RightAnteriorChestWall` | `RightChestWall` | `#7d7dd7` |
| 74 | `LeftPosteriorChestWall` | `LeftChestWall` | `#7d7dd5` |
| 75 | `RightPosteriorChestWall` | `RightChestWall` | `#7d7dd8` |
| 76 | `TracheaCarina` | `Trachea2` | `#7d7ded` |
| 77 | `AorticValve` |  | `#7de6ed` |
| 78 | `VenaCava` | `Mediastinum` | `#7dcced` |

## Types

| Value | Name | Color |
| --- | --- | --- |
| 0 | `UndefinedType` | `#ffffff` |
| 1 | `NormalParenchyma` | `#fcfcfc` |
| 2 | `Airway` | `#fafafa` |
| 3 | `Vessel` | `#f7f7f7` |
| 4 | `Emphysematous` | `#f5f5f5` |
| 5 | `GroundGlass` | `#f2f2f2` |
| 6 | `Reticular` | `#f0f0f0` |
| 7 | `Nodular` | `#ededed` |
| 8 | `ObliqueFissure` | `#1feb05` |
| 9 | `HorizontalFissure` | `#0303f0` |
| 10 | `MildParaseptalEmphysema` | `#e6e6e6` |
| 11 | `ModerateParaseptalEmphysema` | `#e3e3e3` |
| 12 | `SevereParaseptalEmphysema` | `#e0e0e0` |
| 13 | `MildBulla` | `#dedede` |
| 14 | `ModerateBulla` | `#dbdbdb` |
| 15 | `SevereBulla` | `#d9d9d9` |
| 16 | `MildCentrilobularEmphysema` | `#d6d6d6` |
| 17 | `ModerateCentrilobularEmphysema` | `#d4d4d4` |
| 18 | `SevereCentrilobularEmphysema` | `#d1d1d1` |
| 19 | `MildPanlobularEmphysema` | `#cfcfcf` |
| 20 | `ModeratePanlobularEmphysema` | `#ccb2cc` |
| 21 | `SeverePanlobularEmphysema` | `#c9c9c9` |
| 22 | `AirwayWallThickening` | `#c7c7c7` |
| 23 | `AirwayCylindricalDilation` | `#c4c4c4` |
| 24 | `VaricoseBronchiectasis` | `#c2c2c2` |
| 25 | `CysticBronchiectasis` | `#bfbfbf` |
| 26 | `CentrilobularNodule` | `#bdbdbd` |
| 27 | `Mosaicing` | `#bababa` |
| 28 | `ExpiratoryMalacia` | `#b8b8b8` |
| 29 | `SaberSheath` | `#b5b5b5` |
| 30 | `OutPouching` | `#b2b2b2` |
| 31 | `MucoidMaterial` | `#b0b0b0` |
| 32 | `PatchyGasTrapping` | `#adadad` |
| 33 | `DiffuseGasTrapping` | `#ababab` |
| 34 | `LinearScar` | `#a8a8a8` |
| 35 | `Cyst` | `#a6a6a6` |
| 36 | `Atelectasis` | `#a3a3a3` |
| 37 | `Honeycombing` | `#a1a1a1` |
| 38 | `Trachea` | `#828080` |
| 39 | `MainBronchus` | `#8c4512` |
| 40 | `UpperLobeBronchus` | `#ffa600` |
| 41 | `AirwayGeneration3` | `#ffff03` |
| 42 | `AirwayGeneration4` | `#ff03ff` |
| 43 | `AirwayGeneration5` | `#82ff00` |
| 44 | `AirwayGeneration6` | `#0380ff` |
| 45 | `AirwayGeneration7` | `#820080` |
| 46 | `AirwayGeneration8` | `#828000` |
| 47 | `AirwayGeneration9` | `#038080` |
| 48 | `AirwayGeneration10` | `#737070` |
| 49 | `Calcification` | `#828282` |
| 50 | `Artery` | `#0000fc` |
| 51 | `Vein` | `#fc0000` |
| 52 | `PectoralisMinor` | `#00fc00` |
| 53 | `PectoralisMajor` | `#fc0300` |
| 54 | `AnteriorScalene` | `#757575` |
| 55 | `Fissure` | `#ed031a` |
| 56 | `VesselGeneration0` | `#000000` |
| 57 | `VesselGeneration1` | `#00ff00` |
| 58 | `VesselGeneration2` | `#00ffff` |
| 59 | `VesselGeneration3` | `#ffff00` |
| 60 | `VesselGeneration4` | `#ff00ff` |
| 61 | `VesselGeneration5` | `#80ff00` |
| 62 | `VesselGeneration6` | `#0080ff` |
| 63 | `VesselGeneration7` | `#800080` |
| 64 | `VesselGeneration8` | `#808000` |
| 65 | `VesselGeneration9` | `#008080` |
| 66 | `VesselGeneration10` | `#707070` |
| 67 | `ParaseptalEmphysema` | `#00ad00` |
| 68 | `CentrilobularEmphysema` | `#00b0b0` |
| 69 | `PanlobularEmphysema` | `#0000b2` |
| 70 | `SubcutaneousFat` | `#fc03fc` |
| 71 | `VisceralFat` | `#94a633` |
| 72 | `IntermediateBronchus` | `#d9bfd9` |
| 73 | `LowerLobeBronchus` | `#ff0500` |
| 74 | `SuperiorDivisionBronchus` | `#fa8073` |
| 75 | `LingularBronchus` | `#0008ff` |
| 76 | `MiddleLobeBronchus` | `#40e0d1` |
| 77 | `BronchiectaticAirway` | `#40e0cf` |
| 78 | `NonBronchiectaticAirway` | `#40decf` |
| 79 | `AmbiguousBronchiectaticAirway` | `#40dbcf` |
| 80 | `Muscle` | `#e60000` |
| 81 | `Hernia` | `#e80000` |
| 82 | `BoneMarrow` | `#eb0000` |
| 83 | `Bone` | `#ed0000` |
| 84 | `InterstitialLungDisease` | `#f00000` |
| 85 | `SubpleuralLine` | `#030503` |
| 86 | `Nodule` | `#030505` |
| 87 | `BenignNodule` | `#030508` |
| 88 | `MalignantNodule` | `#03050a` |
| 89 | `Septum` | `#03080a` |
| 90 | `Fibronodular` | `#05080a` |
| 91 | `Mesothelioma` | `#08080a` |
| 92 | `NormalInflamed` | `#0a080a` |
| 93 | `NormalNotInflamed` | `#0d080a` |
| 94 | `Systole` | `#0d080d` |
| 95 | `Diastole` | `#0d080f` |
| 96 | `InjuredParenchyma` | `#0d0812` |
| 97 | `Lumen` | `#0d0814` |
| 98 | `Wall` | `#0d0817` |
| 99 | `AirwayBranch` | `#0d0a1a` |
| 100 | `VesselBranch` | `#0d0d1c` |
| 101 | `LymphNode` | `#0d0f1f` |

## Image features

| Value | Name |
| --- | --- |
| 0 | `UndefinedFeature` |
| 1 | `CTArtifact` |
| 2 | `CTBeamHardening` |
| 3 | `CTStreakArtifact` |
| 4 | `CTMotion` |
| 5 | `CTCardiacMotion` |
| 6 | `CTBreathingMotion` |

## Planes

| Value | Name |
| --- | --- |
| 0 | `UndefinedPlane` |
| 1 | `Sagittal` |
| 2 | `Coronal` |
| 3 | `Axial` |
