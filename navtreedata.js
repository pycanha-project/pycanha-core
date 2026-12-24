/*
 @licstart  The following is the entire license notice for the JavaScript code in this file.

 The MIT License (MIT)

 Copyright (C) 1997-2020 by Dimitri van Heesch

 Permission is hereby granted, free of charge, to any person obtaining a copy of this software
 and associated documentation files (the "Software"), to deal in the Software without restriction,
 including without limitation the rights to use, copy, modify, merge, publish, distribute,
 sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:

 The above copyright notice and this permission notice shall be included in all copies or
 substantial portions of the Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
 BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
 DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

 @licend  The above is the entire license notice for the JavaScript code in this file
*/
var NAVTREE =
[
  [ "pycanha-core", "index.html", [
    [ "Current implementation status", "index.html#autotoc_md3", null ],
    [ "How it works", "index.html#autotoc_md4", null ],
    [ "Build and runtime status", "index.html#autotoc_md5", null ],
    [ "Additional documentation", "index.html#autotoc_md6", null ],
    [ "pycanha-core", "md_README.html", [
      [ "License", "md_README.html#autotoc_md1", null ]
    ] ],
    [ "Index", "md_docs_2index.html", null ],
    [ "Formulas", "md_docs_2formulas.html", [
      [ "Evaluation order", "md_docs_2formulas.html#autotoc_md9", null ],
      [ "Formula kinds", "md_docs_2formulas.html#autotoc_md10", null ],
      [ "Expressions", "md_docs_2formulas.html#autotoc_md11", null ],
      [ "Shapes", "md_docs_2formulas.html#autotoc_md12", null ],
      [ "Templates", "md_docs_2formulas.html#autotoc_md13", null ],
      [ "Tables", "md_docs_2formulas.html#autotoc_md14", [
        [ "Out of range", "md_docs_2formulas.html#autotoc_md15", null ]
      ] ],
      [ "Derivatives", "md_docs_2formulas.html#autotoc_md16", null ],
      [ "Callable formulas", "md_docs_2formulas.html#autotoc_md17", null ],
      [ "Origins and generated formulas", "md_docs_2formulas.html#autotoc_md18", null ],
      [ "Compilation and model changes", "md_docs_2formulas.html#autotoc_md19", null ],
      [ "Evaluation", "md_docs_2formulas.html#autotoc_md20", [
        [ "Thread count", "md_docs_2formulas.html#autotoc_md21", null ]
      ] ]
    ] ],
    [ "Temperature-dependent IR emissivity", "md_docs_2retracer.html", [
      [ "Emissivity tables", "md_docs_2retracer.html#autotoc_md23", null ],
      [ "Construction", "md_docs_2retracer.html#autotoc_md24", null ],
      [ "What it owns", "md_docs_2retracer.html#autotoc_md25", null ],
      [ "Radiative couplings that do not change", "md_docs_2retracer.html#autotoc_md26", null ],
      [ "Life cycle", "md_docs_2retracer.html#autotoc_md27", null ],
      [ "Pattern and overflow", "md_docs_2retracer.html#autotoc_md28", null ],
      [ "Retrace trigger and convergence", "md_docs_2retracer.html#autotoc_md29", null ],
      [ "Steady-state convergence", "md_docs_2retracer.html#autotoc_md30", null ],
      [ "Report", "md_docs_2retracer.html#autotoc_md31", null ],
      [ "Restrictions", "md_docs_2retracer.html#autotoc_md32", null ]
    ] ],
    [ "Logging and Profiling", "md_docs_2logging.html", [
      [ "Output format", "md_docs_2logging.html#autotoc_md34", null ],
      [ "Logger accessors", "md_docs_2logging.html#autotoc_md35", null ],
      [ "Runtime level control", "md_docs_2logging.html#autotoc_md36", null ],
      [ "Compile-time log stripping", "md_docs_2logging.html#autotoc_md37", [
        [ "CMake example", "md_docs_2logging.html#autotoc_md38", null ],
        [ "Conan profile example", "md_docs_2logging.html#autotoc_md39", null ]
      ] ],
      [ "Relationship between runtime and compile-time control", "md_docs_2logging.html#autotoc_md40", null ],
      [ "Profiling", "md_docs_2logging.html#autotoc_md41", null ],
      [ "Python integration contract", "md_docs_2logging.html#autotoc_md42", null ]
    ] ],
    [ "Intel MKL Configuration", "md_docs_2mkl-configuration.html", [
      [ "Overview", "md_docs_2mkl-configuration.html#autotoc_md44", null ],
      [ "Build Options", "md_docs_2mkl-configuration.html#autotoc_md45", null ],
      [ "Current Dependency Flow", "md_docs_2mkl-configuration.html#autotoc_md46", [
        [ "1. Conan installs MKL from pip", "md_docs_2mkl-configuration.html#autotoc_md47", null ],
        [ "2. CMake only consumes <span class=\"tt\">MKL_DIR</span>", "md_docs_2mkl-configuration.html#autotoc_md48", null ]
      ] ],
      [ "Typical Commands", "md_docs_2mkl-configuration.html#autotoc_md49", null ],
      [ "Runtime Notes", "md_docs_2mkl-configuration.html#autotoc_md50", null ],
      [ "Troubleshooting", "md_docs_2mkl-configuration.html#autotoc_md51", [
        [ "<span class=\"tt\">MKL_DIR is not defined</span>", "md_docs_2mkl-configuration.html#autotoc_md52", null ],
        [ "Linker cannot find MKL libraries (Linux)", "md_docs_2mkl-configuration.html#autotoc_md53", null ],
        [ "Runtime error loading MKL shared libraries", "md_docs_2mkl-configuration.html#autotoc_md54", null ]
      ] ]
    ] ],
    [ "Using the tools", "md_docs_2tools.html", [
      [ "Code formatting tools", "md_docs_2tools.html#autotoc_md56", [
        [ "clang-format", "md_docs_2tools.html#autotoc_md57", null ]
      ] ],
      [ "Static analysis tools", "md_docs_2tools.html#autotoc_md58", [
        [ "clang-tidy", "md_docs_2tools.html#autotoc_md59", null ],
        [ "cpplint", "md_docs_2tools.html#autotoc_md60", null ],
        [ "cppcheck", "md_docs_2tools.html#autotoc_md61", null ],
        [ "CodeQL", "md_docs_2tools.html#autotoc_md62", null ]
      ] ],
      [ "Testing tools", "md_docs_2tools.html#autotoc_md63", [
        [ "Catch2", "md_docs_2tools.html#autotoc_md64", null ],
        [ "Code coverage", "md_docs_2tools.html#autotoc_md65", null ]
      ] ],
      [ "Documentation", "md_docs_2tools.html#autotoc_md66", [
        [ "Doxygen + graphviz + Doxygen Awesome CSS", "md_docs_2tools.html#autotoc_md67", null ]
      ] ],
      [ "Package managers: Conan", "md_docs_2tools.html#autotoc_md68", [
        [ "conanfile.py", "md_docs_2tools.html#autotoc_md69", null ],
        [ "Conan profiles", "md_docs_2tools.html#autotoc_md70", null ],
        [ "Current repository usage", "md_docs_2tools.html#autotoc_md71", null ]
      ] ]
    ] ],
    [ "Development workflow", "md_docs_2workflow.html", [
      [ "Releases and versioning", "md_docs_2workflow.html#autotoc_md73", null ],
      [ "Documentation", "md_docs_2workflow.html#autotoc_md74", null ]
    ] ],
    [ "CI/CD", "md_docs_2cicd.html", [
      [ "Continuous validation on <span class=\"tt\">main</span> and pull requests", "md_docs_2cicd.html#autotoc_md76", [
        [ "Code Checks", "md_docs_2cicd.html#autotoc_md77", null ],
        [ "CI", "md_docs_2cicd.html#autotoc_md78", null ],
        [ "Coverage", "md_docs_2cicd.html#autotoc_md79", null ],
        [ "Documentation", "md_docs_2cicd.html#autotoc_md80", null ]
      ] ],
      [ "Release-time publication", "md_docs_2cicd.html#autotoc_md81", [
        [ "Deploy", "md_docs_2cicd.html#autotoc_md82", null ]
      ] ]
    ] ],
    [ "FAQ", "md_docs_2faq.html", [
      [ "CMake not found", "md_docs_2faq.html#autotoc_md84", null ],
      [ "Eigen3 not found after conan install", "md_docs_2faq.html#autotoc_md85", null ]
    ] ],
    [ "Namespaces", "namespaces.html", [
      [ "Namespace List", "namespaces.html", "namespaces_dup" ],
      [ "Namespace Members", "namespacemembers.html", [
        [ "All", "namespacemembers.html", null ],
        [ "Functions", "namespacemembers_func.html", null ],
        [ "Variables", "namespacemembers_vars.html", null ],
        [ "Typedefs", "namespacemembers_type.html", null ],
        [ "Enumerations", "namespacemembers_enum.html", null ]
      ] ]
    ] ],
    [ "Classes", "annotated.html", [
      [ "Class List", "annotated.html", "annotated_dup" ],
      [ "Class Index", "classes.html", null ],
      [ "Class Hierarchy", "hierarchy.html", "hierarchy" ],
      [ "Class Members", "functions.html", [
        [ "All", "functions.html", "functions_dup" ],
        [ "Functions", "functions_func.html", "functions_func" ],
        [ "Variables", "functions_vars.html", null ],
        [ "Enumerations", "functions_enum.html", null ]
      ] ]
    ] ],
    [ "Files", "files.html", [
      [ "File List", "files.html", "files_dup" ]
    ] ]
  ] ]
];

var NAVTREEINDEX =
[
"Instrumentor_8hpp_source.html",
"classpycanha_1_1Node.html#a9d353422656473e7e6edd9369914a98b",
"classpycanha_1_1Nodes.html#ad440c52fc6a91c50639f1869fd245726",
"classpycanha_1_1solvers_1_1Solver.html#a6c35ecaf5a08f16779c997f132ed012e",
"md_docs_2formulas.html#autotoc_md16",
"structpycanha_1_1ExistingDataReport.html#ab743586f9e279c0d4097fd69891b4c52",
"structpycanha_1_1solvers_1_1ResolvedSettings.html#a10fe5b60d8e2562819706ff3718e834f"
];

var SYNCONMSG = 'click to disable panel synchronization';
var SYNCOFFMSG = 'click to enable panel synchronization';
var LISTOFALLMEMBERS = 'List of all members';