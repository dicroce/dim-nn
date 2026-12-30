
#ifndef __mm_h
#define __mm_h

#include <utility>
#include <string>
#include <stdexcept>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#else
#include <sys/mman.h>
#endif

static const uint32_t MAX_MAPPING_LEN = 1048576000;

class r_memory_map
{
public:
    enum Flags
    {
        RMM_TYPE_FILE = 0x01,
        RMM_TYPE_ANON = 0x02,
        RMM_SHARED = 0x04,
        RMM_PRIVATE = 0x08,
        RMM_FIXED = 0x10
    };

    enum Protection
    {
        RMM_PROT_NONE = 0x00,
        RMM_PROT_READ = 0x01,
        RMM_PROT_WRITE = 0x02,
        RMM_PROT_EXEC = 0x04
    };

    enum Advice
    {
        RMM_ADVICE_NORMAL = 0x00,
        RMM_ADVICE_RANDOM = 0x01,
        RMM_ADVICE_SEQUENTIAL = 0x02,
        RMM_ADVICE_WILLNEED = 0x04,
        RMM_ADVICE_DONTNEED = 0x08
    };

    r_memory_map() :
        _mem(nullptr),
        _length(0)
    {
    }

    r_memory_map(
        int fd,
        int64_t offset,
        uint32_t len,
        uint32_t prot,
        uint32_t flags
    ) :
        _mem(nullptr),
        _length(len)
    {
        if( fd <= 0 )
            throw std::runtime_error( "Attempting to memory map a bad file descriptor." );

        if( (len == 0) || (len > MAX_MAPPING_LEN) )
            throw std::runtime_error( "Attempting to memory map more than 1gb is invalid." );

        if( !(flags & RMM_TYPE_FILE) && !(flags & RMM_TYPE_ANON) )
            throw std::runtime_error( "A mapping must be either a file mapping, or an anonymous mapping (neither was specified)." );

        if( flags & RMM_FIXED )
            throw std::runtime_error( "r_memory_map does not support fixed mappings." );

#ifdef _WIN32
        _mem = _MapWindows( fd, offset, len, prot, flags );

        if(_mem == nullptr)
            throw std::runtime_error( "Unable to complete file mapping");
#else
        _mem = mmap( NULL,
                    _length,
                    _GetPosixProtFlags( prot ),
                    _GetPosixAccessFlags( flags ),
                    fd,
                    offset );

        if(_mem == MAP_FAILED)
            throw std::runtime_error( "Unable to complete file mapping");
#endif
    }
    
    r_memory_map(const r_memory_map&) = delete;

    r_memory_map(r_memory_map&& other) :
        _mem(std::move(other._mem)),
        _length(std::move(other._length))
    {
        other._mem = nullptr;
        other._length = 0;
    }

    virtual ~r_memory_map() noexcept
    {
        _clear();
    }

    r_memory_map& operator=(const r_memory_map& other) = delete;

    r_memory_map& operator=(r_memory_map&& other) noexcept
    {
        if(this != &other)
        {
            _clear();

            _mem = std::move(other._mem);
            other._mem = nullptr;
            _length = std::move(other._length);
            other._length = 0;
        }

        return *this;
    }

    inline void* map() const
    {
        return _mem;
    }

    inline uint32_t length() const
    {
        return _length;
    }

    inline bool mapped() const
    {
        return _mem != nullptr;
    }

    void advise(int advice, void* addr = nullptr, size_t length = 0) const
    {
#ifdef _WIN32
        // Advice is only a performance hint, so it is ignored on Windows.
        (void)advice; (void)addr; (void)length;
#else
        int posixAdvice = _GetPosixAdvice( advice );

        int err = madvise( (addr)?addr:_mem, (length>0)?length:_length, posixAdvice );

        if( err != 0 )
            throw std::runtime_error( "Unable to apply memory mapping advice." );
#endif
    }

    void flush(void* addr = nullptr, size_t length = 0, bool now = true)
    {
#ifdef _WIN32
        // This starts the writes but doesn't wait for the disk, even if now is true.
        (void)now;
        int err = FlushViewOfFile( (addr)?addr:_mem, (length>0)?length:_length ) ? 0 : -1;
#else
        int err = msync( (addr)?addr:_mem, (length>0)?length:_length, (now) ? MS_SYNC : MS_ASYNC );
#endif

        if( err != 0 )
            throw std::runtime_error("Unable to sync memory mapped file.");
    }

private:
    void _clear() noexcept
    {
        if(_mem != nullptr)
        {
#ifdef _WIN32
            UnmapViewOfFile( _mem );
#else
            munmap( _mem, _length );
#endif
            _mem = nullptr;
        }
    }

#ifdef _WIN32
    // Returns nullptr on failure. Note: offset must be a multiple of 64k on Windows.
    static void* _MapWindows( int fd, int64_t offset, uint32_t len, uint32_t prot, uint32_t flags )
    {
        if( (prot & RMM_PROT_EXEC) || !(prot & (RMM_PROT_READ | RMM_PROT_WRITE)) )
            throw std::runtime_error( "Only read and write mappings are supported on Windows." );

        const bool anon = (flags & RMM_TYPE_ANON) != 0;

        DWORD page = PAGE_READONLY;
        DWORD access = FILE_MAP_READ;
        if( prot & RMM_PROT_WRITE )
        {
            // Writes to a private file mapping must not reach the file
            const bool copy = !anon && (flags & RMM_PRIVATE);
            page = copy ? PAGE_WRITECOPY : PAGE_READWRITE;
            access = copy ? FILE_MAP_COPY : (FILE_MAP_READ | FILE_MAP_WRITE);
        }

        // A size of 0 means the size of the file, so mapping past its end fails instead of growing it.
        HANDLE file = anon ? INVALID_HANDLE_VALUE : (HANDLE)_get_osfhandle( fd );
        HANDLE mapping = CreateFileMappingA( file, NULL, page, 0, anon ? len : 0, NULL );
        if( mapping == NULL )
            return nullptr;

        const uint64_t start = anon ? 0 : (uint64_t)offset;
        void* mem = MapViewOfFile( mapping, access, (DWORD)(start >> 32), (DWORD)start, len );

        CloseHandle( mapping ); // The view keeps the mapping alive
        return mem;
    }
#else
    int _GetPosixProtFlags( int prot ) const
    {
        int osProtFlags = 0;

        if( prot & RMM_PROT_READ )
            osProtFlags |= PROT_READ;
        if( prot & RMM_PROT_WRITE )
            osProtFlags |= PROT_WRITE;
        if( prot & RMM_PROT_EXEC )
            osProtFlags |= PROT_EXEC;

        return osProtFlags;
    }
    int _GetPosixAccessFlags( int flags ) const
    {
        int osFlags = 0;

        if( flags & RMM_TYPE_FILE )
            osFlags |= MAP_FILE;
        if( flags & RMM_TYPE_ANON )
            osFlags |= MAP_ANONYMOUS;
        if( flags & RMM_SHARED )
            osFlags |= MAP_SHARED;
        if( flags & RMM_PRIVATE )
            osFlags |= MAP_PRIVATE;
        if( flags & RMM_FIXED )
            osFlags |= MAP_FIXED;

        return osFlags;
    }
    int _GetPosixAdvice( int advice ) const
    {
        int posixAdvice = 0;

        if( advice & RMM_ADVICE_RANDOM )
            posixAdvice |= MADV_RANDOM;
        if( advice & RMM_ADVICE_SEQUENTIAL )
            posixAdvice |= MADV_SEQUENTIAL;
        if( advice & RMM_ADVICE_WILLNEED )
            posixAdvice |= MADV_WILLNEED;
        if( advice & RMM_ADVICE_DONTNEED )
            posixAdvice |= MADV_DONTNEED;

        return posixAdvice;
    }
#endif

    void* _mem;
    uint32_t _length;
};

class fil
{
public:
    fil(const std::string& name, const std::string& mode) :
        _f(fopen(name.c_str(), mode.c_str()))
    {
        if(!_f)
            throw std::runtime_error("Unable to open " + name);
    }
    ~fil()
    {
        if(_f)
            fclose(_f);
    }

    int fd()
    {
#ifdef _WIN32
        return _fileno(_f);
#else
        return fileno(_f);
#endif
    }
private:
    FILE* _f;
};

#endif