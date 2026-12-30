"""Remove fringe patterns from OmegaCAM multi-extension FITS images."""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from numpy.typing import NDArray

IDX_TO_ID: dict[int, int] = {
    1: 65, 2: 66, 3: 67, 4: 68,
    5: 73, 6: 74, 7: 75, 8: 76,
    9: 81, 10: 82, 11: 83, 12: 84,
    13: 89, 14: 90, 15: 91, 16: 92,
    17: 69, 18: 70, 19: 71, 20: 72,
    21: 77, 22: 78, 23: 79, 24: 80,
    25: 85, 26: 86, 27: 87, 28: 88,
    29: 93, 30: 94, 31: 95, 32: 96,
}

ID_TO_IDX = {v: k for k, v in IDX_TO_ID.items()}


def get_local_flux(
    data: NDArray[np.float64],
    x_coordinate: int,
    y_coordinate: int,
    box_size: int,
) -> float:
    """
    Return the median flux in an odd-sized box around a coordinate.

    Args:
        data: 2D array of image data.
        x_coordinate: X coordinate of the center of the box.
        y_coordinate: Y coordinate of the center of the box.
        box_size: Size of the box (must be a positive odd integer).

    Returns:
        The median flux in the box.
    """
    if box_size < 1 or box_size % 2 == 0:
        raise ValueError("box_size must be a positive odd integer.")

    half = box_size // 2
    y_min = max(0, y_coordinate - half)
    y_max = min(data.shape[0], y_coordinate + half + 1)
    x_min = max(0, x_coordinate - half)
    x_max = min(data.shape[1], x_coordinate + half + 1)

    stamp = data[y_min:y_max, x_min:x_max]
    return float(np.median(stamp))


def get_control_pairs_from_header(header: fits.Header) -> tuple[list[str], int]:
    """
    Extracts control pairs from the fringe map header.

    Args:
        header: FITS header object.

    Returns:
        A list of control pair coordinate strings and the count of pairs.
    """
    header_txt = header.get('HISTORY')[2:]
    pairs_coord_list = []
    for txt_lg in header_txt:
        pairs_coord_list.append(str(txt_lg).strip())
    return pairs_coord_list, len(pairs_coord_list)


def remove_fringes(image_path: Path, fringe_map_path: Path, output_path: Path, box_size: int):
    """
    Automatically removes fringe patterns from a CCD image using control pairs.
    Save the defringed image in a new FITS file.

    Args:
        image_path: Path to the FITS image to defringe.
        fringe_map_path: Path to the master fringe map FITS image.
        output_path: Path to save the cleaned output FITS image.
        box_size: Size of the box used for median local flux.
    """

    with fits.open(image_path) as im_hdu, fits.open(fringe_map_path) as fringe_hdu:
        primary_hdu = fits.PrimaryHDU(header=im_hdu[0].header)
        primary_hdu.header['COMMENT'] = f'Master fringe map: {fringe_map_path.name}'
        hdulist = fits.HDUList([primary_hdu])

        for idx in range(1, 33):
            im_data = im_hdu[idx].data
            header = im_hdu[idx].header
            fringe_data = fringe_hdu[idx].data
            fringe_header = fringe_hdu[idx].header

            # Load control pairs from text file
            # Expected format per line: x_bright, y_bright, x_dark, y_dark
            control_pairs, pair_total_count = get_control_pairs_from_header(fringe_header)
            pair_count = pair_total_count
            ratios = []
            
            # Measure flux differences and calculate ratios for each control pair
            for i, pair in enumerate(control_pairs):
                pair = pair.split()
                xb, yb, xd, yd = float(pair[0]), float(pair[1]), float(pair[2]), float(pair[3])
                xb, yb, xd, yd = int(xb), int(yb), int(xd), int(yd)
                    
                if box_size == 1:
                    df_im = im_data[yb, xb] - im_data[yd, xd]
                    df_fringe = fringe_data[yb, xb] - fringe_data[yd, xd]
                else:
                    im_bright = get_local_flux(im_data, xb, yb, box_size)
                    im_dark = get_local_flux(im_data, xd, yd, box_size)
                    df_im = im_bright - im_dark

                    fringe_bright = get_local_flux(fringe_data, xb, yb, box_size)
                    fringe_dark = get_local_flux(fringe_data, xd, yd, box_size)
                    df_fringe = fringe_bright - fringe_dark

                if df_fringe != 0:
                    ratio = df_im / df_fringe
                    if ratio < 0:
                        print(f"Warning: CCD #{IDX_TO_ID[idx]}'s control pair {i+1} has negative flux difference ({df_im}) in science image --> skipped")
                        pair_count -= 1
                        continue
                    if ratio > 2:
                        print(f"Warning: CCD #{IDX_TO_ID[idx]}'s control pair {i+1} has very high ratio ({ratio}) --> skipped")
                        pair_count -= 1
                        continue
                    ratios.append(ratio)
                else:
                    print(f"Warning: CCD #{IDX_TO_ID[idx]}'s control pair {i+1} ({pair}) has zero denominator in fringe map.")

            if not ratios:
                raise ValueError(f"CCD #{IDX_TO_ID[idx]} has no valid control pairs could be evaluated.")

            scale_factor = np.median(ratios)
            cleaned_data = im_data - (scale_factor * fringe_data)

            hdu_out = fits.CompImageHDU(
                    data=cleaned_data,
                    header=header,
                    compression_type='RICE_1',
                    quantize_level=16.0,
                    )
            hdu_out.header['HISTORY'] = f"Total control pairs evaluated: {pair_count}/{pair_total_count}"
            hdu_out.header['HISTORY'] = f"Median box size used for flux measurement: {box_size}x{box_size}" if box_size > 1 else "No box averaging used for flux measurement"
            hdu_out.header['HISTORY'] = f"Defringed with scale factor: {scale_factor:.6f}"
            hdulist.append(hdu_out)

    hdulist.writeto(output_path, overwrite=True, output_verify="fix")
    print(f"Successfully saved defringed image to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Defringe OmegaCAM Multi-Extension FITS files."
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="Path to the folder containing the calibrated FITS files",
    )
    parser.add_argument(
        "--fmap", "-m",
        type=str,
        required=True,
        help="Path to the master fringe map",
    )
    parser.add_argument(
        "--box", "-b",
        type=int,
        default=5,
        help="Size of the box (in pixels) for local flux measurement.",
    )

    args = parser.parse_args()

    script_dir = Path(__file__).parent
    calibrated_folder = script_dir / "data" / "calibrated" / Path(args.input)
    output_dir = script_dir / "data" / "defringed" / Path(args.input)
    fmap_path = script_dir / "data" / "fringe_map" / Path(args.fmap)
    box_size = args.box

    calibrated_files = sorted([str(p) for p in calibrated_folder.glob("*.fits.fz")])
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    for file in calibrated_files:
        output_file = output_dir / f'{Path(file).name.replace(".fits.fz", ".defringed.fits.fz")}'
        remove_fringes(file, fmap_path, output_file, box_size)