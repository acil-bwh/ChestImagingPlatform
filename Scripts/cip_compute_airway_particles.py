#!/usr/bin/env python3

import os
import nrrd

from cip_python.particles.airway_particles import AirwayParticles
from cip_python.particles.multires_airway_particles import MultiResAirwayParticles
from cip_python.utils.tool_runner import run_tool

class AirwayParticlesPipeline:
  """Class that implements a vessel particle extraction pipeline for a given region
     This tools currently depends on Teem, ITKTools and CIP
  Parameters
  ---------

  """
  def __init__(self,ct_file_name,pl_file_name,regions,tmp_dir,output_prefix,init_method='Frangi',airway_mask_name=None,\
                lth=100,sth=80,voxel_size=0,min_scale=0.7,max_scale=4,crop=0,rate=1,multires=False,justparticles=False,clean_cache=True,ct_kernel=None,airway_seed=None,wall_peeling=True,down_sample_rate_particles=1):

    assert init_method == 'Frangi' or init_method == 'Threshold' or init_method == 'StrainEnergy' or init_method == 'AirwaySegmentation' or init_method == 'AirwayMask'

    if init_method == 'AirwaySegmentation' and (ct_kernel is None or airway_seed is None):
        print ("CT reconstruction kernel or airway seed point was not set")
        exit()
        
    if init_method == 'AirwayMask' and airway_mask_name is None:
        print ("Airway mask was not set")
        exit()

    self._ct_file_name=ct_file_name
    self._pl_file_name=pl_file_name
    self._regions=regions
    self._tmp_dir=tmp_dir
    self._output_prefix=output_prefix
    self._init_method=init_method
    self._lth=lth
    self._sth=sth
    self._voxel_size=voxel_size
    self._min_scale=min_scale
    self._max_scale=max_scale
    self._crop=crop
    self._rate=rate
    self._multires=multires
    self._justparticles=justparticles
    self._clean_cache=clean_cache
    self._airway_mask_name=airway_mask_name
    self._ct_kernel=ct_kernel
    self._airway_seed=airway_seed
    self._wall_peeling=wall_peeling
    self._down_sample_rate_particles=down_sample_rate_particles

    self._case_id = str.split(os.path.basename(ct_file_name),'.')[0]

    #Internal params
    #Distance from wall that we don't want to consider in the initialization (negative= outside the lung, positive= inside the lung)
    self._distance_from_wall = 2.0
    #Threshold on the airwayness map (for particles initialization mask)
    self._airwayness_th = 0.5
    #Intensity threshold (for particles initialization mask)
    self._intensity_th = -800

  def execute(self):

    header=nrrd.read_header(self._ct_file_name)
    
    max_z=header['sizes'][2]
    spacing=[header['space directions'][kk][kk] for kk in range(3)]

    if len(self._crop) < 2:
      crop_flag = False
    else:
      if self._crop[0]<0:
        self._crop[0]=0
      elif self._crop[1]>max_z:
        crop_flag = False
 
      crop_flag = True

    ct_file_name = self._ct_file_name
    pl_file_name = self._pl_file_name

    #Data preprocessing (cropping and/or resampling) before region based analysis
    if self._justparticles == False:
      
      #Crop volume if flag is set
      ct_file_name_crop = os.path.join(self._tmp_dir,self._case_id + "_crop.nrrd")
      pl_file_name_crop = os.path.join(self._tmp_dir,self._case_id + "_croppartialLungLabelMap.nrrd")
      if crop_flag == True:
        if self._rate == 1:
          ratestr = "="
        else:
          ratestr = 'x%f' % self._rate 

        run_tool("unu crop -min 0 0 {z1:d} -max M M {z2:d} -i {image} | "
                 "unu resample -k {kernel} -s = = {ratestr} -o {out}",
                 echo=True, z1=self._crop[0], z2=self._crop[1], image=ct_file_name,
                 out=ct_file_name_crop, ratestr=ratestr, kernel="cubic:1,0")
        run_tool("unu crop -min 0 0 {z1:d} -max M M {z2:d} -i {image} | "
                 "unu resample -k {kernel} -s = = {ratestr} -o {out}",
                 echo=True, z1=self._crop[0], z2=self._crop[1], image=pl_file_name,
                 out=pl_file_name_crop, ratestr=ratestr, kernel="cheap")
        ct_file_name = ct_file_name_crop
        pl_file_name = pl_file_name_crop

      #Do resampling to isotropic voxel size to compute accurate scale measurements
      ct_file_name_resample = os.path.join(self._tmp_dir,self._case_id + "_resample.nrrd")
      pl_file_name_resample = os.path.join(self._tmp_dir,self._case_id + "_resamplepartialLungLabelMap.nrrd")

      if self._voxel_size>0:
        run_tool("unu resample -k {kernel} -s x{f1:f} x{f2:f} x{f3:f} -i "
                 "{image} -o {out}",
                 image=ct_file_name, out=ct_file_name_resample, kernel="tent",
                 f1=float(spacing[0])/self._voxel_size,
                 f2=float(spacing[1])/self._voxel_size,
                 f3=float(spacing[2])/self._voxel_size)
        run_tool("unu resample -k {kernel} -s x{f1:f} x{f2:f} x{f3:f} -i "
                 "{image} -o {out}",
                 image=pl_file_name, out=pl_file_name_resample, kernel="cheap",
                 f1=float(spacing[0])/self._voxel_size,
                 f2=float(spacing[1])/self._voxel_size,
                 f3=float(spacing[2])/self._voxel_size)
        ct_file_name = ct_file_name_resample
        pl_file_name = pl_file_name_resample
        

    for ii in self._regions:
        rtag = ii.lower()
        tmpDir = os.path.join(self._tmp_dir,rtag)
        if os.path.exists(tmpDir) == False:
            os.mkdir(tmpDir)

        # Define FileNames that will be used
        pl_file_nameRegion= os.path.join(tmpDir,self._case_id + "_" + rtag + "_partialLungLabelMap.nrrd")
        ct_file_nameRegion= os.path.join(tmpDir,self._case_id + "_" + rtag + ".nrrd")
        featureMapFileNameRegion = os.path.join(tmpDir,self._case_id + "_" + rtag + "_featureMap.nrrd")
        maskFileNameRegion = os.path.join(tmpDir,self._case_id + "_" + rtag + "_mask.nrrd")
        particlesFileNameRegion = os.path.join(self._output_prefix+ "_" + rtag + "AirwayParticles.vtk")

        if self._justparticles == False:

            #Create SubVolume Region
            run_tool("CropLung --cipr {region} -m 0 -v -1200 --ict {ct_in} "
                     "--ilm {lm_in} --oct {ct_out} --olm {lm_out}",
                     region=ii, ct_in=ct_file_name, lm_in=pl_file_name,
                     ct_out=ct_file_nameRegion, lm_out=pl_file_nameRegion)

            #Extract Lung Region + Distance map to peel lung
            run_tool("ExtractChestLabelMap -r {region} -i {lm_in} -o "
                     "{lm_out}",
                     region=ii, lm_in=pl_file_nameRegion,
                     lm_out=pl_file_nameRegion)

            run_tool("unu 2op gt {lm_in} 0.5 -o {lm_out}",
                     lm_in=pl_file_nameRegion, lm_out=pl_file_nameRegion)

            if self._wall_peeling == True:
                run_tool("ComputeDistanceMap -l {lm_in} -d {distance_map} -s "
                         "1 -p -m Maurer",
                         echo=True, lm_in=pl_file_nameRegion,
                         distance_map=pl_file_nameRegion)

                # tmpCommand ="pxdistancetransform -in %(lm-in)s -out %(distance-map)s"
                # tmpCommand = tmpCommand % {'lm-in':pl_file_nameRegion,'distance-map':pl_file_nameRegion}
                # tmpCommand = os.path.join(path['ITKTOOLS_PATH'],tmpCommand)
                # #print tmpCommand
                # subprocess.call( tmpCommand, shell=True )

                run_tool("unu 2op gt {distance_map} {distance:f} | "
                         "unu convert -t ushort | "
                         "unu save -f nrrd -e gzip -o {lm_out}",
                         distance_map=pl_file_nameRegion,
                         distance=self._distance_from_wall,
                         lm_out=pl_file_nameRegion)
#
            # Compute Frangi
            if self._init_method == 'Frangi':
                run_tool("ComputeFeatureStrength -i {image} -m Frangi -f "
                         "ValleyLine --std {minscale:f},{maxscale:f},4 --ssm "
                         "1 --alpha 0.5 --beta 0.5 --C 50 -o {out}",
                         echo=True, image=ct_file_nameRegion,
                         out=featureMapFileNameRegion,
                         minscale=self._min_scale, maxscale=self._max_scale)

                #Hist equalization, threshold Feature strength and masking
                run_tool("unu 2op x {feat} {mask} -t float | "
                         "unu heq -b 10000 -a 0.5 -s 2 | "
                         "unu 2op gt - {airwayness_th:f} | "
                         "unu convert -t ushort | "
                         "unu save -f nrrd -e gzip -o {out}",
                         echo=True, feat=featureMapFileNameRegion,
                         mask=pl_file_nameRegion,
                         airwayness_th=self._airwayness_th,
                         out=maskFileNameRegion)
            elif self._init_method == 'StrainEnergy':
                run_tool("ComputeFeatureStrength -i {image} -m StrainEnergy "
                         "-f RidgeLine --std {minscale:f},{maxscale:f},4 "
                         "--ssm 1 --alpha 0.2 --beta 0.1 --kappa 0.5 --nu "
                         "0.1 -o {out}",
                         echo=True, image=ct_file_nameRegion,
                         out=featureMapFileNameRegion,
                         minscale=self._min_scale, maxscale=self._max_scale)
                    
                #Hist equalization, threshold Feature strength and masking
                run_tool("unu 2op x {feat} {mask} -t float | "
                         "unu heq -b 10000 -a 0.5 -s 2 | "
                         "unu 2op gt - {airwayness_th:f} | "
                         "unu convert -t ushort | "
                         "unu save -f nrrd -e gzip -o {out}",
                         echo=True, feat=featureMapFileNameRegion,
                         mask=pl_file_nameRegion,
                         airwayness_th=self._airwayness_th,
                         out=maskFileNameRegion)
            elif self._init_method == 'Threshold':
                run_tool("unu 2op lt {image} {intensity_th:f} | "
                         "unu 2op x - {mask} | "
                         "unu convert -t ushort | "
                         "unu save -f nrrd -e gzip -o {out}",
                         echo=True, image=ct_file_nameRegion,
                         mask=pl_file_nameRegion,
                         intensity_th=self._intensity_th,
                         out=maskFileNameRegion)
            elif self._init_method == 'AirwaySegmentation':
                #Segment airways from original image 
                airwaysFileName = os.path.join(tmpDir,self._case_id + "_" + rtag + "_airways.nrrd")
                run_tool("SegmentLungAirways --i {image} --o {out} --k "
                         "{kernel} --s {seed} --r WholeAirway",
                         image=ct_file_name, out=airwaysFileName,
                         kernel=self._ct_kernel, seed=self._airway_seed)
                
                run_tool("CropLung --cipr {region} -m 0 -v 0 --ict {mask_in} "
                         "--ilm {lm_in} --oct {mask_out} --olm {lm_out}",
                         region=ii, mask_in=airwaysFileName,
                         lm_in=pl_file_name, mask_out=maskFileNameRegion,
                         lm_out=pl_file_nameRegion)
                
                #Hist equalization, threshold Feature strength and masking
#                tmpCommand = "unu 2op x %(feat)s %(mask)s -t float | unu heq -b 10000 -a 0.5 -s 2 | unu 2op gt - %(airwayness_th)f  | unu convert -t short -o %(out)s"
#                tmpCommand = tmpCommand % {'feat':featureMapFileNameRegion,'mask':pl_file_nameRegion,'airwayness_th':self._airwayness_th,'out':maskFileNameRegion}
#                subprocess.call( tmpCommand, shell=True )     
                
            elif self._init_method == 'AirwayMask':
                mask_name = self._airway_mask_name
                run_tool("CropLung --cipr {region} -m 0 -v 0 --ict {mask_in} "
                         "--ilm {lm_in} --oct {mask_out} --olm {lm_out}",
                         region=ii, mask_in=mask_name, lm_in=pl_file_name,
                         mask_out=maskFileNameRegion,
                         lm_out=pl_file_nameRegion)
                
#                tmpCommand = "unu 2op x %(feat)s %(mask)s -t float | unu heq -b 10000 -a 0.5 -s 2 | unu 2op gt - %(airwayness_th)f  | unu convert -t short -o %(out)s"
#                tmpCommand = tmpCommand % {'feat':featureMapFileNameRegion,'mask':pl_file_nameRegion,'airwayness_th':self._airwayness_th,'out':maskFileNameRegion}
#                subprocess.call( tmpCommand , shell=True)
            
            #Binary Thinning
            run_tool("GenerateBinaryThinning3D -i {image} -o {out}",
                     image=maskFileNameRegion, out=maskFileNameRegion)

        # Airway Particles For the Region
        if self._multires==False:
            particlesGenerator = AirwayParticles(ct_file_nameRegion,particlesFileNameRegion,tmpDir,maskFileNameRegion,live_thresh=self._lth,seed_thresh=self._sth,min_intensity=-1100,max_intensity=-500,max_scale=self._max_scale,down_sample_rate=self._down_sample_rate_particles)
            particlesGenerator._clean_tmp_dir=self._clean_cache
            particlesGenerator._interations_phase3 = 70
            particlesGenerator._irad_phase3 = 0.9
            particlesGenerator._srad_phase3 = 4
            particlesGenerator._verbose = 1
            if self._init_method == 'AirwayMask':
                particlesGenerator._permissive = True
            particlesGenerator.execute()
        else:
            particlesGenerator = MultiResAirwayParticles(ct_file_nameRegion,particlesFileNameRegion,tmpDir,maskFileNameRegion,live_thresh=self._lth,seed_thresh=self._sth,max_scale=self._max_scale)
            particlesGenerator._clean_tmp_dir=self._clean_cache
            particlesGenerator.execute()

if __name__ == "__main__":
  import argparse

  parser = argparse.ArgumentParser(description='Airway particle extraction pipeline')
  parser.add_argument("-i", dest="ct_file_name",required=True)
  parser.add_argument("-l",dest="pl_file_name",required=True)
  parser.add_argument("-o",dest="output_prefix",required=True)
  parser.add_argument("--tmpDir", dest="tmp_dir",required=True)
  parser.add_argument("-r",dest="regions",required=True)
  parser.add_argument("--liveTh",dest="lth",type=float,default=100)
  parser.add_argument("--seedTh",dest="sth",type=float,default=80)
  parser.add_argument("-s", dest="voxel_size",type=float,default=0)
  parser.add_argument("--crop",dest="crop",default="0")
  parser.add_argument("--rate",dest="rate",type=float,default=1,help='Downsampling of original CT volume along z-direction')
  parser.add_argument("--downsamplerate",dest="down_sample_rate",type=float,default=1,help='Downsampling to perform during particles extraction. Recommended if structures are large')
  parser.add_argument("--minscale",dest="min_scale",type=float,default=0.7)
  parser.add_argument("--maxscale",dest="max_scale",type=float,default=4)
  parser.add_argument("--init",dest="init_method",default="Frangi")
  parser.add_argument("-airwaymask",dest="airway_mask_name",default=None)
  parser.add_argument("--multires",dest="multires",action="store_true",default = False)
  parser.add_argument("--justparticles",dest="justparticles",action="store_true",default=False)
  parser.add_argument("--cleanCache",action="store_true", dest="clean_cache", default=False)
  parser.add_argument("--ctKernel",dest="ct_kernel", default=None)
  parser.add_argument("--seed", dest="airway_seed",default=None)
  parser.add_argument("--no_wall_peeling", dest="no_wall_peeling",action="store_true",default=False)

  op  = parser.parse_args()
  assert op.init_method == 'Frangi' or op.init_method == 'Threshold' or op.init_method == 'StrainEnergy' or op.init_method == 'AirwaySegmentation' or op.init_method == 'AirwayMask'

  #region = [2,3]
  #region=[2]
  #regionTag = ['right','left']
  crop = [int(kk) for kk in str.split(op.crop,',')]
  regions = [kk for kk in str.split(op.regions,',')]

  if op.no_wall_peeling == False:
    wall_peeling = True
  else:
    wall_peeling = False

  ap=AirwayParticlesPipeline(op.ct_file_name,op.pl_file_name,regions,op.tmp_dir,op.output_prefix,op.init_method,op.airway_mask_name,\
                             op.lth,op.sth,op.voxel_size,op.min_scale,op.max_scale,crop,op.rate,op.multires,op.justparticles,op.clean_cache,op.ct_kernel,op.airway_seed,wall_peeling,op.down_sample_rate)

  ap.execute()
