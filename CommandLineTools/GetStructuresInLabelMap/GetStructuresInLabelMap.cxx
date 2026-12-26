/** \file
 *  \ingroup commandLineTools 
 *  \details This 
 *
 *  $Date$
 *  $Revision$
 *  $Author$
 *
 */


#include "cipChestConventions.h"
#include "cipHelper.h"
#include "cipLabelDiscovery.h"
#include "GetStructuresInLabelMapCLP.h"

int main( int argc, char *argv[] )
{

  PARSE_ARGS;
    
  cip::ChestConventions conventions;

  std::cout << "Reading label map..." << std::endl;
  cip::LabelMapReaderType::Pointer reader = cip::LabelMapReaderType::New();
    reader->SetFileName(labelMapFileName.c_str());
  try
    {
    reader->Update();
    }
  catch (itk::ExceptionObject &excp)
    {
    std::cerr << "Exception caught reading label mape:";
    std::cerr << excp << std::endl;

    return cip::LABELMAPREADFAILURE;
    }

  for ( unsigned short label : cip::GetLabels( reader->GetOutput() ) )
    {
    std::cout << conventions.GetChestRegionNameFromValue( label ) << "\t";
    std::cout << conventions.GetChestTypeNameFromValue( label ) << std::endl;
    }

  std::cout << "DONE." << std::endl;

  return cip::EXITSUCCESS;
}

