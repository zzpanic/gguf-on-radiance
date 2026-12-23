# tools/g4r_env.sh: sourced by the scripts that read G4R_* settings. Before the rename to g4r they were Q4G_*, and an old
# name that is set still counts: it becomes its G4R_ name. Both set to different values stops the script with both named,
# as the plugins stop (plugins/g4r_env.h): neither is picked quietly.
for _v in $(env | sed -n 's/^Q4G_\([A-Za-z0-9_]*\)=.*/\1/p'); do
  if eval "[ -n \"\${G4R_$_v+x}\" ]"; then
    eval "[ \"\$G4R_$_v\" = \"\$Q4G_$_v\" ]" || { eval "echo \"g4r: G4R_$_v=\$G4R_$_v and Q4G_$_v=\$Q4G_$_v are both set and differ (Q4G_$_v is the old name): unset one\"" >&2; exit 1; }
  else
    eval "export G4R_$_v=\"\$Q4G_$_v\""
  fi
done
unset _v
