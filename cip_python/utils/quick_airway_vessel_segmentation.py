import os
import shutil

from .tool_runner import run_tool

class quickAirwayVesselSegmentator:
    """General purpose class for detecting vessels and airways.

    This class extracts vessels and airways and produces a labelmap consisting of the
        whole lung but excluding the vessels and airways.         
              
    Scale limits depend on structure size:
    For large, use: minscale=2  maxscale=10
    For small, use: minscale=0.7 maxscale=2
    Both: minscale=0.7 maxscale=10
    
       
    Parameters 
    ----------    
    
    min_scale: float 
        lower scale limit
    max_scale: float 
        lower scale limit        
    vesselness_th: float 
        vesselness thinkness  
    airwayness_th: float 
        airwayness thinkness  
    extract_airways: boolean
       set to true if airways are to be extracted                                         
    extract_vessels: boolean
       set to true if vessels are to be extracted  
    C_airway: integer
        C parameter for the airways
        The C param is based on the image contrast and depends on the amount of noise. 

    C_vessel: integer
        C parameter for the vessels
    """
    def __init__(self, min_scale=0.7, max_scale=4, vesselness_th=0.28, airwayness_th=0.4, extract_airways=True, extract_vessels=False,
        C_airway=80, C_vessel=245):
        self._min_scale = min_scale
        self._max_scale = max_scale
        self._vesselness_th = vesselness_th
        self._airwayness_th = airwayness_th
        self._extract_airways= extract_airways
        self._extract_vessels= extract_vessels
        self._C_airway = C_airway
        self._C_vessel = C_vessel
        
    def execute(self, ct_file_name, maskFileName, temp_dir, pl_file_name):
        """
        executes the airway / vessel segmentation
        
        Inputs
        -----
        ct_file_name : String
            Full path to input CT filename
        pl_file_name : String
            full path to input partial lung labelmap filename
        maskFileName :String
            full path to output mask file name. The mask is set to 0 where there are 
            vessels / airways.   
        """

        case_id = ct_file_name.split('/')[-1].split('.')[0]
        print(case_id)
        featureMapFileName = os.path.join(temp_dir,case_id +   "_featureMap.nrrd")
        maskFileNameVessel = os.path.join(temp_dir,case_id +   "_vesselMask.nrrd")
        maskFileNameAirway = os.path.join(temp_dir,case_id +   "_airwayMask.nrrd")
        
        #Vessel (only airways working properly now...)
        if (self._extract_vessels):
            print("Extracting vessels..")
            # The C param is based on the image contrast and defendants on the amount of noise. 
            # alpha and beta are frangi parameters
            run_tool("ComputeFeatureStrength -i {ct} -m Frangi -f RidgeLine "
                     "--std {min_scale:f},7,{max_scale:f} --ssm 1 "
                     "--alpha 0.63 --beta 0.51 --C {C} -o {feature_map}",
                     echo=True, ct=ct_file_name, min_scale=self._min_scale,
                     max_scale=self._max_scale, C=self._C_vessel,
                     feature_map=featureMapFileName)

            #Hist equalization, threshold Feature strength and masking
            run_tool("unu 2op x {feature_map} {lm} -t float | "
                     "unu heq -b 10000 -a 0.96 -s 5 | "
                     "unu 2op gt - {threshold:f} | "
                     "unu convert -t short -o {out}", echo=True,
                     feature_map=featureMapFileName, lm=pl_file_name,
                     threshold=self._vesselness_th, out=maskFileNameVessel)

        if (self._extract_airways):
            #Airway
            print("Extracting Airways..")
            run_tool("ComputeFeatureStrength -i {ct} -m Frangi -f ValleyLine "
                     "--std {min_scale:f},4,{max_scale:f} --ssm 1 "
                     "--alpha 0.5 --beta 0.5 --C {C} -o {feature_map}",
                     echo=True, ct=ct_file_name, min_scale=self._min_scale,
                     max_scale=self._max_scale, C=self._C_airway,
                     feature_map=featureMapFileName)

            #Hist equalization, threshold Feature strength and masking
            run_tool("unu 2op x {feature_map} {lm} -t float | "
                     "unu heq -b 10000 -a 0.5 -s 2 | "
                     "unu 2op gt - {threshold:f} | "
                     "unu convert -t short -o {out}", echo=True,
                     feature_map=featureMapFileName, lm=pl_file_name,
                     threshold=self._airwayness_th, out=maskFileNameAirway)

        # Combine both or copy one of them to final output
        if (self._extract_vessels and self._extract_airways):
            run_tool("unu 2op min {vessels} {airways} -o {out}", echo=True,
                     vessels=maskFileNameVessel, airways=maskFileNameAirway,
                     out=maskFileName)
        elif(self._extract_airways ):
            shutil.copy(maskFileNameAirway, maskFileName)
        elif(self._extract_vessels ):
            shutil.copy(maskFileNameVessel, maskFileName)


if __name__ == "__main__":
  import argparse

  parser = argparse.ArgumentParser(description='Airway and vessel extraction pipeline.')
  parser.add_argument("--in_ct", dest="ct_file_name",required=True, help='Input CT filename.')
  parser.add_argument("--in_partial", dest="pl_file_name",required=True, help='Input partial lung labelmap filename.')
  parser.add_argument("--out_mask", dest="out_mask_file_name",required=True, help='Output mask filename. Extracted structures\
    (vessels, airways) will have a value of 0.')
  parser.add_argument("--temp_dir", dest="temp_dir",required=True, help='Directory to store the temp data.')
    
  parser.add_argument("--structure_size",dest="structure_size",default="all", help='Options are small, large, all \
    (for small and large structures).')

  parser.add_argument("--vesselness_th",dest="vesselness_th",type=float,default=0.38, help='Vesselness thickness.')
  parser.add_argument("--airwayness_th",dest="airwayness_th",type=float,default=0.5, help='Airwayness thickness.')
  parser.add_argument("--C_airway",dest="C_airway",default=80, help='The C param is based on the image contrast and depends on the amount of noise. ')
  parser.add_argument("--C_vessel",dest="C_vessel",default=245, help='The C param is based on the image contrast and depends on the amount of noise. ')

  parser.add_argument("--extract_airways", help='Set to True if we want to extract airways. Default: True.', dest="extract_airways", action='store_true')
  parser.add_argument("--extract_vessels", help='Set to True if we want to extract airways. Default: False.', dest="extract_vessels", action='store_true')

  options  = parser.parse_args()
  minscale=0.7 
  maxscale=10 
  if (options.structure_size =="all"):
      minscale=0.7 
      maxscale=10
  elif (options.structure_size =="large"):
      minscale=2  
      maxscale=10
  elif (options.structure_size =="small"):
      minscale=0.7 
      maxscale=2
  else:
      raise ValueError("wrong structure_size option.")
 
  """
  Example usage: python -m cip_python.utils.quick_airway_vessel_segmentation
    --in_ct case.nrrd --in_partial case_partialLungLabelMap.nrrd
    --out_mask case_airwayVesselMask.nrrd --temp_dir tmp --extract_airways
  """
  
        
  vad = quickAirwayVesselSegmentator(min_scale=minscale, max_scale=maxscale, \
    vesselness_th=options.vesselness_th, airwayness_th=options.airwayness_th, extract_airways=options.extract_airways, \
    extract_vessels=options.extract_vessels, C_airway=options.C_airway, C_vessel=options.C_vessel)
    
  vad.execute(options.ct_file_name, options.out_mask_file_name, options.temp_dir, options.pl_file_name)
  
  
