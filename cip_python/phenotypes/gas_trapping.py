#!/usr/bin/env python3

import os
import nrrd
import numpy as np
import scipy.stats as stats
import csv

from optparse import OptionParser

from cip_python.common import ChestConventions
from cip_python.utils import RegionTypeParser, run_tool

# Name of each region in the CSV file, and chest region that it has
REGIONS = [('Global', 'WholeLung'), ('Upper', 'UpperThird'),
           ('Middle', 'MiddleThird'), ('Lower', 'LowerThird')]


def get_region_masks(label_map):
  """Get a mask of the lung and of each one of its thirds.

  The thirds can have either one label for both lungs, or one for each lung.
  """
  parser = RegionTypeParser(label_map)
  return [parser.get_mask(ChestConventions.GetChestRegionValueFromName(region))
          for _, region in REGIONS]


if __name__ == "__main__":
  parser = OptionParser()

  parser.add_option("-i",dest="inspCID",help="case ID for inspiratory image")
  parser.add_option("-e",dest="expCID",help="case ID for expiratory image")
  parser.add_option("-s",dest="sigma",help="sigma for initial smoothing [default: %default]", type="float",default=1)
  parser.add_option("-r",dest="rate",help="initial upsampling/downsampling rate [default: %default]", type="float", default=1)
  parser.add_option("-o",dest="out_filename", help="output CSV file for gas trapping phenotpyes")
  parser.add_option("--tmpDir",dest="tmp_dir",help="temporary directory" )
  parser.add_option("--dataDir", dest="data_dir",help="data directory for the case IDs")

  (options, args) = parser.parse_args()

  insp_cid = options.inspCID
  exp_cid = options.expCID
  sigma = options.sigma
  rate = options.rate
  tmp_dir = options.tmp_dir
  data_dir = options.data_dir
  out_filename = options.out_filename

  # Set up input and output and temp volumes
  insp  = os.path.join(data_dir,insp_cid + ".nhdr")
  exp = os.path.join(data_dir,exp_cid + ".nhdr")
  insp_tmp = os.path.join(tmp_dir,insp_cid + ".nhdr")
  exp_tmp = os.path.join(tmp_dir,exp_cid + ".nhdr")
  exp_to_insp = os.path.join(data_dir,exp_cid + "_to_" + insp_cid + ".nhdr")
  exp_to_insp_tmp = os.path.join(tmp_dir,exp_cid + "_to_" + insp_cid + ".nhdr")

  deformation_prefix = os.path.join(data_dir,exp_cid + "_to_" + insp_cid + "_tfm_")
  deformation_prefix_tmp = os.path.join(tmp_dir,exp_cid + "_to_" + insp_cid + "_tfm_")

  affine_tfm = deformation_prefix + "0GenericAffine.mat"
  elastic_tfm = deformation_prefix + "1Warp.nii.gz"
  elastic_inv_tfm = deformation_prefix + "1InverseWarp.nii.gz"

  insp_mask = os.path.join(data_dir,insp_cid + "_partialLungLabelMap.nhdr")
  exp_mask = os.path.join(data_dir,exp_cid + "_partialLungLabelMap.nhdr")
  insp_mask_tmp = os.path.join(tmp_dir,insp_cid + "_partialLungLabelMap.nhdr")
  exp_mask_tmp = os.path.join(tmp_dir,exp_cid + "_partialLungLabelMap.nhdr")

  jacobian_tmp = deformation_prefix_tmp + "jacobian.nhdr"
  jacobian_nifti_tmp = deformation_prefix_tmp + "jacobian.nii.gz"

  #Conditions input images: Gaussian blurring to account for SHARP kernel
  #Compute tissue compartment volume (silly linear mapping)
  for im in [insp,exp_to_insp]:
    out = os.path.join(tmp_dir,os.path.basename(im))
    run_tool("unu resample -i {im} -s x1 x1 = -k dgauss:{sigma:f},3 | "
             "unu resample -s x{rate:f} x{rate:f} x{rate:f} -k tent -o {out}",
             echo=True, im=im, sigma=sigma, rate=rate, out=out)

  #Define region labels and variables
  regions_labels=[name for name, _ in REGIONS]

  #Define phenotypes labels
  phenos_labels=['fSAD','RMperc','Jac']
  phenos=dict()

  # Compute Gas Trapping metrics based on Galban's paper

  insp_im , insp_header = nrrd.read(insp_tmp)
  reg_exp_im ,  reg_exp_header = nrrd.read(exp_to_insp_tmp)
  insp_mask_im , insp_mask_header = nrrd.read(insp_mask)
  region_masks = get_region_masks(insp_mask_im)

  fSAD=list()
  gastrapping_mask=  np.logical_and(insp_im > -950, reg_exp_im < -856)
  for ii,region_mask in enumerate(region_masks):
    #print ii,gastrapping_mask[region_mask].sum(),region_mask.sum()
    fSAD.append(100*gastrapping_mask[region_mask].sum()/float(region_mask.sum()));
    print ("Gas trapping region "+ regions_labels[ii] + " is "+ str(fSAD[ii]))

  phenos[phenos_labels[0]]=fSAD

  # Compute Gas Trapping metric using Jacobian
  run_tool("ANTSJacobian 3 {warp} {out}", echo=True, warp=elastic_tfm,
           out=deformation_prefix_tmp)
  run_tool("c3d {nifti} -o {out}", echo=True, nifti=jacobian_nifti_tmp,
           out=jacobian_tmp)
  run_tool("unu resample -k tent -s {*sizes} -i {jacobian} -o {jacobian}",
           echo=True, sizes=insp_header['sizes'][:3], jacobian=jacobian_tmp)

  jac_im, jac_header = nrrd.read(jacobian_tmp)

  #Compute residual mass image:
  mass_th = [50,75,100]
  mass_im = (reg_exp_im - insp_im) * jac_im
  resmass = list()
  for th in mass_th:
    mass_mask = np.logical_and(mass_im < th, insp_im > -950)
    tmplist = list()
    for ii,region_mask in enumerate(region_masks):
      tmplist.append(100*mass_mask[region_mask].sum()/float(region_mask.sum()))
      print ("Residual mask % "+ regions_labels[ii] + " for th " + str(th) + " is " + str(tmplist[ii]))
    resmass.append(tmplist)

  phenos[phenos_labels[1]]=resmass

  #nrrd.write('mass.nrrd',mass_im,insp_header)

  # Obtain histogram metrics from the Jacobian
  jacstats = list()
  for ii,region_mask in enumerate(region_masks):
    Jmean = np.mean(jac_im[region_mask])
    Jstd = np.std(jac_im[region_mask])
    Jkur = stats.kurtosis(jac_im[region_mask])
    Jskew = stats.skew(jac_im[region_mask])
    jacstats.append([Jmean,Jstd,Jkur,Jskew])
    print ("Residual mask % "+ regions_labels[ii] + " is " + str(jacstats[ii]))

  phenos[phenos_labels[2]]=jacstats

  # Save results to CSV table
  title=list()
  data=list()
  for ii,rr in enumerate(regions_labels):
    title.append(rr + " " + phenos_labels[0])
    data.append(phenos[phenos_labels[0]][ii])

  for ii,rr in enumerate(regions_labels):
    for jj,th in enumerate(mass_th):
      title.append(rr + " " + phenos_labels[1] + "(" + str(th) + ")")
      data.append(phenos[phenos_labels[1]][jj][ii])

  for ii,rr in enumerate(regions_labels):
    for jj,statsL in enumerate(['Mean','Std','Kurtosis','Skewness']):
      title.append(rr + " " + phenos_labels[2] + " " + statsL)
      data.append(phenos[phenos_labels[2]][ii][jj])

  ff=open(out_filename, 'w', newline='')
  csv_writer=csv.writer(ff,delimiter=',')
  csv_writer.writerows([title,data])
  ff.close()
