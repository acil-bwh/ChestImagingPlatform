#include "itkTestMain.h"

#if defined(WIN32) && !defined(USE_STATIC_CIP_LIBS)
#define MODULE_IMPORT __declspec(dllimport)
#else
#define MODULE_IMPORT
#endif

// Comment copied from ThesholdTest.cxx; This will be linked against the ModuleEntryPoint in RealignLib
extern "C" MODULE_IMPORT int ModuleEntryPoint(int, char *[]);


void RegisterTests()
{
	// ITK's ShapeLabelMapFilter takes the cube root of a tiny negative number. The
	// label map doesn't use the result, so don't let the test driver stop on it
	itk::FloatingPointExceptions::Disable();

	StringToTestFunctionMap["ModuleEntryPoint"] = ModuleEntryPoint;
}