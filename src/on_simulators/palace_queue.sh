#!/bin/sh
# Queue of Palace runs on the computer with Palace; palace.py copies it there and calls it. Every run is a folder next to this file:
#   config.json, mesh.msh, command, label, limit    what to do
#   ready       complete and in the queue; the order is that of the names, which begin with the time
#   pid         number of its session, while it runs
#   tries       a line for every start; more than one after a restart of the computer
#   cancelled   to be deleted
#   code        it has ended: the exit code, or "lost" after three starts without an end
# One worker at a time holds the lock and takes the runs one by one. It ends with the last run; every call here starts it again if there is
# work, so after a restart of the computer the queue goes on with the first call.
# Files here:
#   shutdown         switch the computer off when no run is left: the boot it was asked in, the seconds to wait before, the command.
#                    It is deleted before the command and is void after a restart, so a computer that was just switched on stays on.
#   shutdown.failed  the same after a command that did not work; what it said is in shutdown.log
cd "$(dirname "$0")" || exit 1
all=$PWD

next() {
    for f in */ready; do
        [ -e "$f" ] && [ ! -s "${f%/ready}/code" ] && echo "${f%/ready}" && return 0
    done
    return 1
}

# in the folder of a run: is it running? After a restart of the computer the number may belong to another program, so its folder is compared
alive() {
    p=$(cat pid 2> /dev/null)
    [ -n "$p" ] && [ "$(readlink "/proc/$p/cwd")" = "$(pwd -P)" ]
}

# the whole session: timeout and mpirun make groups of their own
stop() { alive && pkill -s "$p"; true; }

# nohup first: the connection may close before the worker has a session of its own
wake() { next > /dev/null && nohup setsid -f sh "$all/queue.sh" work < /dev/null > /dev/null 2>&1; true; }

boot() { cat /proc/sys/kernel/random/boot_id; }

due() { [ "$(sed -n 1p shutdown 2> /dev/null)" = "$(boot)" ]; }

runs() {
    while name=$(next); do
        (cd "$name" && one "$name")
    done
}

one() {
    stop  # left by a worker that was killed
    rm -rf pid out
    echo start >> tries
    if [ "$(wc -l < tries)" -gt 3 ]; then
        echo lost > code
        return
    fi
    date +%s > started
    # cancel writes `cancelled` and then reads `pid`; here it is the other way round, so one of the two sees the other
    setsid -w sh -c 'echo $$ > pid; [ -e cancelled ] || exec sh ./command' > log.txt 2>&1 < /dev/null 9>&-
    code=$?
    if [ -e cancelled ]; then
        cd "$all" && rm -rf "$1"
    else
        date +%s > ended
        echo $code > code.new && mv code.new code
    fi
}

if [ -n "$2" ] && [ "$1" != add ] && [ "$1" != off ] && [ ! -e "$2/ready" ]; then
    echo gone
    exit
fi

case $1 in
work)
    exec 9> lock
    flock -w 5 9 || exit 0  # the other worker will see the new run when it ends the present one
    runs
    ;;
last)  # waits for the worker, however long, then does what was added meanwhile and switches off
    exec 9> lock
    flock 9
    runs
    left=$(sed -n 2p shutdown 2> /dev/null)
    while due; do
        if next > /dev/null; then
            runs
            left=$(sed -n 2p shutdown 2> /dev/null)
        elif [ "$left" -gt 0 ]; then
            sleep 1
            left=$((left - 1))
        else
            mv shutdown shutdown.failed  # not there any more when the computer starts again
            sync
            sh -c "$(sed -n 3p shutdown.failed)" > shutdown.log 2>&1 < /dev/null 9>&- && rm -f shutdown.failed
            exit
        fi
    done
    ;;
off)  # seconds, command
    rm -f shutdown.failed shutdown.log
    { boot; echo "$2"; echo "$3"; } > shutdown.new && mv shutdown.new shutdown
    nohup setsid -f sh "$all/queue.sh" last < /dev/null > /dev/null 2>&1
    ;;
on)
    if due; then echo kept; fi
    rm -f shutdown shutdown.failed shutdown.log
    ;;
add)
    touch "$2/ready"
    wake
    ;;
poll)  # nothing, the code, or "gone"
    wake
    cat "$2/code" 2> /dev/null
    ;;
status)  # name, state, seconds, limit, starts, label
    wake
    now=$(date +%s)
    for f in */ready; do
        [ -e "$f" ] || continue
        (
            cd "${f%/ready}" || exit
            began=$(cat started 2> /dev/null || echo "$now")
            if [ -s code ]; then
                state=$(cat code)
                seconds=$(($(cat ended 2> /dev/null || echo "$began") - began))
            elif [ -e cancelled ]; then
                state=cancelled seconds=0
            elif alive; then
                state=running seconds=$((now - began))
            else
                state=queued seconds=0
            fi
            starts=$(wc -l < tries 2> /dev/null || echo 0)
            printf '%s\t%s\t%s\t%s\t%s\t%s\n' "${f%/ready}" "$state" "$seconds" "$(cat limit)" "$starts" "$(cat label)"
        ) 2> /dev/null
    done
    if due; then state=queued; elif [ -e shutdown.failed ]; then state=1; else exit 0; fi
    printf 'shutdown\t%s\t0\t%s\t0\t%s\n' "$state" "$(cat shutdown shutdown.failed 2> /dev/null | sed -n 2p)" "switch the computer off"
    ;;
cancel)
    cd "$2" || exit 1
    if [ -s code ]; then
        echo ended
    else
        touch cancelled
        stop
        wake
    fi
    ;;
result)  # an archive
    cd "$2" && tar czf - log.txt $(ls out/*.csv 2> /dev/null)
    ;;
remove)
    if [ -s "$2/code" ]; then rm -r "$2"; else echo waiting; fi
    ;;
esac
