#!/bin/bash
# Downloads October-December 2016 flights (US DOT) and 2015-2016 airport weather and forecasts (Iowa State archive).
# Safe to run again: finished files are skipped.
cd "$(dirname "$0")/../data" || exit 1
mkdir -p raw/2016 weather/obs weather/taf
flights() {
  for m in 10 11 12; do
    f=raw/2016/bts_2016_$m.zip
    until unzip -tq "$f" >/dev/null 2>&1; do
      curl -sL --fail -C - -o "$f" "https://www.transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2016_$m.zip" || sleep 10
    done
    echo "FLIGHTS month $m done"
  done
}
AIRPORTS="ATL ORD DFW DEN LAX SFO PHX IAH LAS MSP SEA MCO DTW BOS CLT EWR SLC LGA JFK BWI MDW FLL DCA SAN MIA PHL TPA DAL HOU PDX BNA STL HNL OAK AUS MSY MCI SJC SMF SNA CLE IAD RDU SAT MKE RSW IND SJU PIT CMH PBI OGG CVG ABQ BUR BDL ONT JAX BUF OMA OKC ANC RIC TUS MEM TUL RNO BHM ELP CHS BOI KOA PVD GRR LIH LIT SDF GEG ORF XNA MSN PSP LGB DAY DSM ICT ALB SAV ROC HPN MAF BTR FAT JAN TYS COS CID GSO GSP PNS MHT SGF SHV CAK SBA LEX ITO FAR SYR FSD FWA CAE LFT MOB MYR GRB VPS CRP FNT PWM PIA LBB HSV SBN ISP CHA STT ECP AMA JNU GRK EVV MLI BZN EUG GPT ACY BIS SRQ JAC"
code() { case $1 in HNL) echo PHNL;; OGG) echo PHOG;; KOA) echo PHKO;; LIH) echo PHLI;; ITO) echo PHTO;; ANC) echo PANC;; JNU) echo PAJN;; SJU) echo TJSJ;; STT) echo TIST;; *) echo K$1;; esac; }
get() { # url file first-word
  [ -s "$2.gz" ] && return 0
  for try in 1 2 3 4 5 6; do
    if curl -s --fail --max-time 300 -o "$2.part" "$1" && head -1 "$2.part" | grep -q "^station"; then
      gzip -c "$2.part" > "$2.gz.part" && mv "$2.gz.part" "$2.gz" && rm -f "$2.part"; sleep 1; return 0
    fi
    sleep $((try * 10))
  done
  echo "  could not get $2"; rm -f "$2.part"; return 1
}
weather() {
  B=https://mesonet.agron.iastate.edu/cgi-bin/request; n=0; bad=0
  for a in $AIRPORTS; do
    c=$(code $a); s=$c; [ "${c:0:1}" = K ] && s=$a; n=$((n + 1))
    get "$B/asos.py?station=$s&data=tmpf,dwpf,drct,sknt,gust,vsby,p01i,skyc1,skyc2,skyc3,skyl1,skyl2,skyl3,wxcodes&sts=2014-12-31T00:00:00Z&ets=2017-01-01T12:00:00Z&tz=Etc/UTC&format=onlycomma&missing=empty&trace=0.0001&latlon=no&elev=no&report_type=3,4" weather/obs/$a.csv || bad=$((bad + 1))
    if [ $n -le 100 ]; then get "$B/taf.py?station=$c&sts=2014-12-31T00:00Z&ets=2017-01-01T12:00Z&fmt=csv" weather/taf/$a.csv || bad=$((bad + 1)); fi
    if [ $n = 1 ] && [ $bad -gt 0 ]; then echo "WEATHER STOPPED: the first airport failed. Check the connection and run again."; return 1; fi
    echo "WEATHER $n of 150 ($a)"
  done
  echo "WEATHER DONE, $bad files missing"
}
flights & weather & wait
echo "ALL FINISHED"
