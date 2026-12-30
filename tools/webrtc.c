#include <string.h>
#include "webrtc/common_audio/vad/vad_core.h"
static VadInstT instance;
static int16_t pcm[480];
void *memcpy(void *d,const void *s,size_t n){return __builtin_memcpy(d,s,n);}
void *memset(void *d,int x,size_t n){return __builtin_memset(d,x,n);}
int16_t *reset(void) {
    if(WebRtcVad_InitCore(&instance) || WebRtcVad_set_mode_core(&instance, 3))return 0;
    return pcm;
}
int frame(void) {return WebRtcVad_CalcVad16khz(&instance,pcm,480)>0;}
