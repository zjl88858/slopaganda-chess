// Windows x64 worker. Keep vendor runtime/DLL lifetime isolated from UCI.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <wchar.h>
#include <io.h>
#include <fcntl.h>
#include <math.h>
#include <onnxruntime_c_api.h>

static const OrtApi *ort;
static void check(OrtStatus *status) {
    if (status) {
        fprintf(stderr, "ONNX Runtime: %s\n", ort->GetErrorMessage(status));
        ort->ReleaseStatus(status);
        exit(2);
    }
}
static void add_directory(const wchar_t *path) {
    if (!AddDllDirectory(path)) {
        fwprintf(stderr, L"AddDllDirectory failed (%lu): %ls\n", GetLastError(), path);
        exit(2);
    }
}
static HMODULE load_runtime(const wchar_t *dir, const wchar_t *name, int optional) {
    wchar_t path[32768];
    if (swprintf(path, 32768, L"%ls\\%ls", dir, name) < 0) exit(2);
    if (optional && GetFileAttributesW(path) == INVALID_FILE_ATTRIBUTES) return NULL;
    HMODULE dll = LoadLibraryExW(path, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!dll) {
        DWORD error = GetLastError();
        // The host already reports the Unicode runtime directory. Keep the
        // worker message readable even when the CRT uses a legacy code page.
        fprintf(stderr,"Cannot load %ls (Win32 %lu)",name,error);
        if (error == ERROR_MOD_NOT_FOUND)
            fprintf(stderr,"; check bundled dependencies and Visual C++ x64: https://aka.ms/vc14/vc_redist.x64.exe");
        if (error == ERROR_BAD_EXE_FORMAT)
            fprintf(stderr,"; expected an intact Windows x64 DLL");
        fputc('\n',stderr);
        exit(2);
    }
    return dll;
}

static const OrtEpDevice *npu_device(OrtEnv *env, const wchar_t *dir, int intel) {
    const char *provider = intel ? "OpenVINOExecutionProvider" : "VitisAIExecutionProvider";
    const wchar_t *plugin = intel ? L"onnxruntime_providers_openvino_plugin.dll" : L"onnxruntime_vitisai_ep.dll";
    wchar_t path[32768];
    if (swprintf(path,32768,L"%ls\\%ls",dir,plugin) < 0) exit(2);
    check(ort->RegisterExecutionProviderLibrary(env,provider,path));
    const OrtEpDevice *const *devices;
    size_t count;
    check(ort->GetEpDevices(env,&devices,&count));
    for (size_t i=0;i<count;i++) {
        // OpenVINO also advertises CPU, GPU and AUTO devices. Never use them.
        if (strcmp(ort->EpDevice_EpName(devices[i]),provider) ||
            ort->HardwareDevice_Type(ort->EpDevice_Device(devices[i])) != OrtHardwareDeviceType_NPU)
            continue;
        if (intel) {
            const OrtKeyValuePairs *metadata = ort->EpDevice_EpMetadata(devices[i]);
            const char *name = metadata ? ort->GetKeyValue(metadata,"ov_device") : NULL;
            if (!name || strcmp(name,"NPU")) continue;
        }
        return devices[i];
    }
    fprintf(stderr,"%s: no compatible NPU found; check %s hardware and driver\n",
            provider,intel ? "Intel AI Boost" : "AMD Ryzen AI");
    exit(2);
}
int wmain(int argc, wchar_t **argv) {
    if (argc != 9) return 2;
    int width=_wtoi(argv[7]);
    int inputs=_wtoi(argv[8]);
    if(width!=64 && width!=512 && width!=2048) return 2;
    int views=(inputs==1536 || inputs==6144)?2:1;
    if(inputs/views!=768 && inputs/views!=3072) return 2;
    // Preserve a dedicated protocol stream even if a vendor EP logs to stdout.
    int fd = _dup(_fileno(stdout));
    _dup2(_fileno(stderr), _fileno(stdout));
    SetStdHandle(STD_OUTPUT_HANDLE, GetStdHandle(STD_ERROR_HANDLE));
    FILE *reply = _fdopen(fd, "wb");
    if (!reply) return 2;
    _setmode(fd, _O_BINARY);
    _setmode(_fileno(stdin), _O_BINARY);
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    add_directory(argv[3]);
    int intel = wcscmp(argv[1], L"npu-intel")==0;
    int npu = intel || wcscmp(argv[1], L"npu")==0;
    if (npu && views!=1) return 2;
    if (!npu && wcscmp(argv[1],L"gpu")!=0) return 2;
    if (npu) add_directory(argv[4]);
    else load_runtime(argv[3],L"DirectML.dll",1);
    wchar_t path[32768];
    HMODULE dll = load_runtime(argv[3],L"onnxruntime.dll",0);
    const OrtApiBase *(ORT_API_CALL *base)(void) = (void*)GetProcAddress(dll,"OrtGetApiBase");
    if (!base || !(ort=base()->GetApi(ORT_API_VERSION))) {
        fprintf(stderr,"ONNX Runtime %s does not provide API %d\n",base ? base()->GetVersionString() : "DLL",ORT_API_VERSION);
        return 2;
    }
    OrtEnv *env; OrtSessionOptions *options; OrtSession *session;
    check(ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING,"slopaganda",&env));
    check(ort->CreateSessionOptions(&options));
    check(ort->SetIntraOpNumThreads(options,1));
    check(ort->DisableMemPattern(options));
    check(ort->AddSessionConfigEntry(options,"session.disable_cpu_ep_fallback","1"));
    HANDLE compile_lock=NULL;
    if (npu) check(ort->SetSessionGraphOptimizationLevel(options,ORT_DISABLE_ALL));
    if (intel) {
        const OrtEpDevice *device=npu_device(env,argv[4],1);
        check(ort->SessionOptionsAppendExecutionProvider_V2(options,env,&device,1,NULL,NULL,0));
    } else if (npu) {
        const OrtEpDevice *device=npu_device(env,argv[4],0);
        char cache_key[80];
        if (!WideCharToMultiByte(CP_UTF8,0,argv[6],-1,cache_key,sizeof(cache_key),NULL,NULL)) return 2;
        swprintf(path,32768,L"Local\\slop-nnue-%ls",argv[6]);
        compile_lock=CreateMutexW(NULL,FALSE,path);
        if(!compile_lock || WaitForSingleObject(compile_lock,INFINITE)==WAIT_FAILED) return 2;
        const char *keys[]={"config_file","cache_key"};
        const char *values[]={"vaiml.json",cache_key};
        check(ort->SessionOptionsAppendExecutionProvider_V2(options,env,&device,1,keys,values,2));
    } else {
        OrtStatus *(ORT_API_CALL *append_dml)(OrtSessionOptions*,int)=(void*)GetProcAddress(dll,"OrtSessionOptionsAppendExecutionProvider_DML");
        if(!append_dml){fprintf(stderr,"DirectML EP not installed\n");return 2;}
        int adapter = _wtoi(argv[5]);
        OrtStatus *status = append_dml(options,adapter);
        if (status) fprintf(stderr,"DirectML adapter %d: check DX12 driver and SLOP_GPU_ID. ",adapter);
        check(status);
    }
    check(ort->CreateSession(env,argv[2],options,&session));
    if(compile_lock){ReleaseMutex(compile_lock);CloseHandle(compile_lock);}
    OrtMemoryInfo *mem;OrtValue *in,*out;
    float x[6144],y[2048]; int count=npu?width:1;
    int64_t shape[]={views,inputs/views,1,1}, output_shape[]={1,count,1,1};
    check(ort->CreateCpuMemoryInfo(OrtArenaAllocator,OrtMemTypeDefault,&mem));
    check(ort->CreateTensorWithDataAsOrtValue(mem,x,sizeof(float)*inputs,shape,4,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&in));
    check(ort->CreateTensorWithDataAsOrtValue(mem,y,sizeof(float)*count,output_shape,4,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&out));
    const char *input="board",*output=npu?"pre":"score";
    unsigned char features[6144];
    fputc(intel ? 'I' : 'R',reply);fflush(reply);
    while(fread(features,1,inputs,stdin)==(size_t)inputs){
        for(int i=0;i<inputs;i++)x[i]=(float)features[i];
        check(ort->Run(session,NULL,&input,(const OrtValue*const*)&in,1,&output,1,&out));
        for(int i=0;i<count;i++) if(!isfinite(y[i])){fprintf(stderr,"nonfinite NNUE output\n");return 2;}
        if(fwrite(y,sizeof(float),count,reply)!=(size_t)count||fflush(reply))break;
    }
    ort->ReleaseValue(out);ort->ReleaseValue(in);ort->ReleaseMemoryInfo(mem);
    ort->ReleaseSession(session);ort->ReleaseSessionOptions(options);ort->ReleaseEnv(env);
    return 0;
}
