"""Generate the near-field regression scan using a separate MechVDE checkout."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any, Literal
from unittest.mock import patch

import h5py
import numpy as np
import yaml


HERE = Path(__file__).resolve().parent
PHASE = '4H_SiC'
IDS = np.array([19, 7, 42])
ROTATIONS = np.array([[.18, -.31, .22], [-.42, .12, .38], [.36, .27, -.24]])
PITCH = .024  # mm per brick
LOWER = np.array([-.037, -.031, -.021])  # asymmetric placement in the sample frame
SHAPE = (4, 2, 3)
Case = Literal['nominal', 'saturated', 'holdout']


def write_specimen(path: Path, lower: np.ndarray, rotations: np.ndarray, holdout: bool, subdivisions: int) -> np.ndarray:
    cells = np.indices(SHAPE).reshape(3, -1).T
    x, y, z = cells.T
    if holdout:
        regions = np.where(x < 1 + (z == 0) + (y == 1), 0, np.where((x >= 2) & (z >= 1), 2, 1))
    else:
        regions = np.where(x < 2 + (z == 2), 0, np.where((y == 1) & (z > 0), 2, 1))
    truth = IDS[regions].reshape(SHAPE)
    mesh_shape = tuple(n * subdivisions for n in SHAPE)
    cells = np.indices(mesh_shape).reshape(3, -1).T
    node_shape = tuple(n + 1 for n in mesh_shape)
    nodes = np.indices(node_shape).reshape(3, -1).T
    element_regions = regions.reshape(SHAPE)[tuple((cells // subdivisions).T)]
    corners = (np.arange(8)[:, None] >> np.arange(3)) & 1
    connectivity = np.ravel_multi_index(np.moveaxis(cells[:, None] + corners, -1, 0),
                                         node_shape)
    with h5py.File(path, 'w') as mesh:
        mesh['nodal_point_coordinates'] = (lower + (PITCH / subdivisions) * nodes).T
        mesh['elemental_connectivity'] = connectivity
        mesh['element_grain_ids'] = IDS[element_regions]
        mesh['element_exp_maps'] = rotations[element_regions].T
    return truth


def generate(mechvde: Path, output: Path, case: Case, subdivisions: int) -> None:
    sys.path.insert(0, str(mechvde.resolve()))
    from MechVDE.Functions import Initialization, Processors

    config = yaml.safe_load((mechvde / 'data/tests/detectors/near_field/VD_configuration.yml').read_text())
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        holdout = case == 'holdout'
        lower = LOWER + [.017, .009, -.014] if holdout else LOWER
        rotations = np.array([[.43, .17, -.28], [-.15, -.43, .25], [.19, -.24, -.50]]) if holdout else ROTATIONS
        truth = write_specimen(work / 'specimen.h5', lower, rotations, holdout, subdivisions)
        io = config['input_output']
        io.update(working_directory=tmp, output_directory=tmp + '/', analysis_name='phantom',
                  materials_filepath=str(HERE.parent / 'materials/materials_variants.h5'),
                  detector_filepath=str(HERE / 'near_instrument.yml'))
        io['mesh'].update(mesh_filepath=str(work / 'specimen.h5'), mesh_file_type='generated_brick',
                          element_type='8_node_brick', shape_function_discritization=1)
        config['experiment'].update(target_grain='None', place_origin_at_target_grain_center=False,
                                    target_grain_orientation_override='None',
                                    omega_range=[7., 187.] if holdout else [0., 180.], num_frames=90)
        beam, sample = config['flightpath']['objects']
        beam.update(width=.8, height=.8, vertical_angular_divergence_distribution='uniform',
                    horizontal_angular_divergence_distribution='uniform', vertical_angular_divergence_value=0.,
                    horizontal_angular_divergence_value=0., energy_bandwidth_value=0.,
                    flux=1.e13 if case == 'saturated' else 1.e10)
        sample.update(material=PHASE, window_width=1., window_height=1.)
        config['flightpath'].update(discritization_per_mm=10, number_of_beam_vectors_to_simulate=1)
        config['computing']['num_cpus'] = 1
        setup = work / 'simulation.yml'
        setup.write_text(yaml.safe_dump(config))
        # This revision still passes a tetrahedron subdivision argument to the
        # brick rule. Its eight-point quadrature only takes an integration order.
        from hexrd.core.transforms import xfcapi
        brick_rule = Initialization.ShapeFunctions.init_8_node_brick

        def brick_quadrature(shape: Any, order: int, subdivisions: int) -> None:
            brick_rule(shape, order)

        with (patch.object(xfcapi, 'makeDetectorRotMat', xfcapi.make_detector_rmat, create=True),
              patch.object(Initialization.ShapeFunctions, 'init_8_node_brick', brick_quadrature)):
            detector, beam_model, specimen, _, _ = Initialization.MechVD_SetUp(str(setup))
        detector.initialize_sparce_imageseries()
        for index in range(specimen.num_grains):
            grain = Initialization.Grain(specimen, index)
            for element in grain.element_list:
                miller_indices = element.hkl_list.astype(np.intp)
                np.testing.assert_array_equal(miller_indices, element.hkl_list)
                element.hkl_list = miller_indices  # MechVDE uses the family column as a NumPy index.
                detector.images, diffracted = Processors.simulate_all_of_an_elements_diffraction_to_local_detector_instance(
                    element, beam_model, detector, specimen, detector.images)
                if not diffracted:
                    raise ValueError(f'No reflections from mesh element {element.element_global_id}')
            print(f'Completed grain {grain.grain_id}', flush=True)
        counts = np.stack([np.clip(frame.toarray(), 0, detector.image_max_value - 1).astype(np.uint16)
                           for frame in detector.images[0]])
        np.savez_compressed(output, counts=counts, omega_edges_deg=np.degrees(detector.omega_frame_bounds),
                            mesh_ids=truth, lower_mm=lower, pitch_mm=PITCH, ids=IDS, exp_maps=rotations)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mechvde', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--case', choices=('nominal', 'saturated', 'holdout'), default='nominal')
    parser.add_argument('--subdivisions', type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    generate(args.mechvde, args.output, args.case, args.subdivisions)
