#include "../music_portal/portal_server.cpp"  // music_portal's source, compiled unchanged into this firmware

#include "ota.h"

// For ota.cpp (same translation unit as music_portal's server, whose handle is file-local there).
httpd_handle_t portal_http_handle() { return s_server; }
