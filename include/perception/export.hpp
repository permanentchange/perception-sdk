#pragma once
// Linux SDK symbol boundary. Internal algorithm and third-party types stay hidden.
#if defined(__GNUC__)
#define PERCEPTION_API __attribute__((visibility("default")))
#else
#define PERCEPTION_API
#endif
