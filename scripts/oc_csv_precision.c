/* Diagnostic CSV precision shim for the installed OpenCourant th_to_csv.
 * csvFileWrite uses fprintf(stream, "%e", (double)float_value), truncating
 * distinct T01 float timestamps. Use nine digits after the decimal to retain
 * all binary32 values. Apply LD_PRELOAD only to the converter process.
 * Other format strings retain their original behavior. No solver data changes.
 */
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

int fprintf(FILE *stream, const char *format, ...) {
    va_list args;
    va_start(args, format);
    const char *precise = strcmp(format, "%e") == 0 ? "%.9e" : format;
    int result = vfprintf(stream, precise, args);
    va_end(args);
    return result;
}
